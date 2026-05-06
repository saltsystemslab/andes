#include "dynamic_hash_table_wrapper.h"
#include "gallatin_allocator_inst.h"

#include <andes/andes.cuh>
#include <andes/utils/dynamic_hash_table.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/testing/testContext.cuh>

#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

using DHT          = DynamicHashTable<uint64_t, uint64_t>;
using TestExecutor = Executor<GpuTaskBase*, TestContext>;

// ─── Global allocator ────────────────────────────────────────────────────────

static bool dht_allocator_initialized = false;
static void ensure_dht_allocator() {
    if (!dht_allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        dht_allocator_initialized = true;
    }
}

// ─── Device helper: allocate / release the hash table ────────────────────────

__global__ void dht_create_kernel(DHT** out, uint64_t initial_cap, uint64_t seed) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        *out = DHT::create(initial_cap, seed);
}

__global__ void dht_release_kernel(DHT* ht) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ht->release();
        andes::global_free(ht);
    }
}

static DHT* make_dht(uint64_t initial_cap, uint64_t seed = 42) {
    DHT** d_ptr;
    cudaMalloc(&d_ptr, sizeof(DHT*));
    dht_create_kernel<<<1, 1>>>(d_ptr, initial_cap, seed);
    cudaDeviceSynchronize();
    DHT* h_ptr;
    cudaMemcpy(&h_ptr, d_ptr, sizeof(DHT*), cudaMemcpyDeviceToHost);
    cudaFree(d_ptr);
    return h_ptr;
}

static void free_dht(DHT* ht) {
    dht_release_kernel<<<1, 1>>>(ht);
    cudaDeviceSynchronize();
}

// ─── Flow functors ────────────────────────────────────────────────────────────

// Spawn N tasks when used with .for_each().
// Accepts a dummy uint32_t so the type (uint32_t) flows through recurse/reduce.
struct SpawnN {
    uint64_t n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint32_t = 0u) const { return DIMS<1>(n); }
};

// ── Insert ──

// Each task: key = ctx.get_task_id(), value = key*2+7.
// Delegates to InsertFunctor so all resize subtasks are spawned correctly.
struct BulkInsertFunctor {
    DHT* ht;
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t = 0u) const {
        uint64_t key = ctx.get_task_id();
        uint64_t val = key * 2 + 7;
        return InsertFunctor<uint64_t, uint64_t>{ht}(ctx, key, val);
    }
};

// ── Reduce ──

struct SumReduceU32 {
    uint32_t state         = 0;
    uint32_t finalized_flag = 0;

    __device__ SumReduceU32() : state(0), finalized_flag(0) {}

    __device__ static constexpr uint32_t default_value() { return 0; }

    template<typename Ctx>
    __device__ uint32_t operator()(Ctx& ctx, uint32_t value) {
        return atomicAdd(&state, value);
    }

    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }

    __device__ uint32_t get_result() const { return state; }
};

// ── Query ──

// Looks up key = ctx.get_task_id(), verifies value == key*2+7.
// Returns 1 on success, 0 on miss or wrong value.
struct LookupVerifyFunctor {
    DHT* ht;
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t = 0u) const {
        uint64_t key      = ctx.get_task_id();
        uint64_t expected = key * 2 + 7;
        uint64_t actual   = 0;
        bool ok = ht->lookup(key, actual) && (actual == expected);
        if (!ok) {
            printf("FAIL key=%llu expected=%llu got=%llu\n",
                   (unsigned long long)key,
                   (unsigned long long)expected,
                   (unsigned long long)actual);
        }
        return wrap(ok ? 1u : 0u);
    }
};

// ─── Executor helper ─────────────────────────────────────────────────────────

// For 1 M keys we need enough task slots to hold the initial wave of inserts
// plus the ~(N-1024) WaitFunctor tasks that appear once the first table fills.
// Peak concurrent tasks ≈ N, each ~96 bytes → 96 MB for the Gallatin pool
// (well within the 8 GB pool allocated above).
static TestExecutor* make_executor() {
    return TestExecutor::generate_on_device(
        64,          // n_queues
        100'000,     // tasks_per_queue  (64 × 100K = 6.4M slots total)
        10'000,      // blocks_in_pool
        1024         // slots_per_block
    );
}

// ─── Test bodies ─────────────────────────────────────────────────────────────

// How many unique keys to insert.  Starting from 1024 slots this triggers
// ~10 on-device resize cycles (1024 → 2048 → … → ≥2M capacity).
//
// Memory budget at N = 1 000 000:
//   • ~1M concurrent WaitFunctor task objects  @ ~96 B each ≈ 96 MB
//   • Hash-table arrays (2 × 2M × 8 B)                     ≈ 32 MB
//   • Executor queue pointers (6.4M × 8 B)                 ≈ 51 MB
//   All well within the 8 GB Gallatin pool.
//
// To stress-test with larger N, increase the Gallatin pool proportionally
// (N × 96 B for WaitFunctor tasks is the dominant cost).
static constexpr uint64_t N_KEYS = 1'000'000;

int test_dht_insert_1m_from_1024() {
    ensure_dht_allocator();

    DHT* ht = make_dht(1024);
    if (!ht) return TEST_FAILURE;

    TestExecutor* executor = make_executor();
    if (!executor) { free_dht(ht); return TEST_FAILURE; }

    auto ins_flow = flow(executor)
        .for_each(SpawnN{N_KEYS})
        .recurse(BulkInsertFunctor{ht})
        .reduce(SumReduceU32{});

    auto fin    = ins_flow.finalize_with_result();
    auto handle = fin.submit(0u);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result    = handle.get();
    uint32_t count = result.template get<0>();

    printf("DHT insert 1M from 1024: inserted=%u, expected=%llu\n",
           count, (unsigned long long)N_KEYS);

    TestExecutor::free_on_device(executor);
    free_dht(ht);

    return (count == (uint32_t)N_KEYS) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_dht_insert_and_query_1m() {
    ensure_dht_allocator();

    DHT* ht = make_dht(1024);
    if (!ht) return TEST_FAILURE;

    // ── Phase 1: insert ───────────────────────────────────────────────────

    {
        TestExecutor* executor = make_executor();
        if (!executor) { free_dht(ht); return TEST_FAILURE; }

        auto ins_flow = flow(executor)
            .for_each(SpawnN{N_KEYS})
            .recurse(BulkInsertFunctor{ht})
            .reduce(SumReduceU32{});

        auto handle = ins_flow.finalize_with_result().submit(0u);
        executor->launch_tasks();
        cudaDeviceSynchronize();

        uint32_t inserted = handle.get().template get<0>();
        printf("DHT insert+query: inserted=%u / %llu\n",
               inserted, (unsigned long long)N_KEYS);

        TestExecutor::free_on_device(executor);

        if (inserted != (uint32_t)N_KEYS) {
            free_dht(ht);
            return TEST_FAILURE;
        }
    }

    // ── Phase 2: query ────────────────────────────────────────────────────

    {
        TestExecutor* executor = make_executor();
        if (!executor) { free_dht(ht); return TEST_FAILURE; }

        auto qry_flow = flow(executor)
            .for_each(SpawnN{N_KEYS})
            .transform(LookupVerifyFunctor{ht})
            .reduce(SumReduceU32{});

        auto handle = qry_flow.finalize_with_result().submit(0u);
        executor->launch_tasks();
        cudaDeviceSynchronize();

        uint32_t found = handle.get().template get<0>();
        printf("DHT insert+query: found=%u / %llu\n",
               found, (unsigned long long)N_KEYS);

        TestExecutor::free_on_device(executor);
        free_dht(ht);

        return (found == (uint32_t)N_KEYS) ? TEST_SUCCESS : TEST_FAILURE;
    }
}
