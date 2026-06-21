// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "dynamic_hash_table_wrapper.h"
#include "gallatin_allocator_inst.h"

#include <andes/andes.cuh>
#include <andes/utils/dynamic_hash_table.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>

using namespace andes;

using DHT          = DynamicHashTable<uint64_t, uint64_t>;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

// ─── Global allocator ────────────────────────────────────────────────────────

// Shared init guard, accessed by both ensure_/reset_ via an inline accessor
// so the static lives in exactly one place across per-test TUs.
inline bool& dht_allocator_initialized_ref() {
    static bool x = false;
    return x;
}

inline void ensure_dht_allocator() {
    if (!dht_allocator_initialized_ref()) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        dht_allocator_initialized_ref() = true;
    }
}

// Init the global allocator once with the requested pool size.  Subsequent
// calls are no-ops — gallatin's init/free is not safely reentrant across the
// same process, so the caller (benchmark binary) must size the pool for the
// largest workload it intends to run.
inline void reset_dht_allocator(uint64_t pool_bytes) {
    if (dht_allocator_initialized_ref()) return;
    andes_test_init_global_allocator(pool_bytes, 42);
    dht_allocator_initialized_ref() = true;
}

// ─── Device helper: allocate / release the hash table ────────────────────────

static __global__ void dht_create_kernel(DHT** out, uint64_t initial_cap, uint64_t seed) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        *out = DHT::create(initial_cap, seed);
}

static __global__ void dht_release_kernel(DHT* ht) {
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
//
// Under compute-sanitizer per-alloc cost balloons by ~30x and 1M
// concurrent task allocations push the suite past any practical SLURM
// budget. Honor ANDES_SANITIZER=1 (set by run_tests.sh ahead of
// compute-sanitizer) by dropping to 1k keys — still exercises the
// resize machinery (1024→2k slots fires a single resize) without
// hitting runtime gallatin contention.
static const uint64_t N_KEYS =
    (std::getenv("ANDES_SANITIZER") != nullptr) ? 1'000ULL : 1'000'000ULL;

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
    uint32_t count = result;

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

        uint32_t inserted = handle.get();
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

        uint32_t found = handle.get();
        printf("DHT insert+query: found=%u / %llu\n",
               found, (unsigned long long)N_KEYS);

        TestExecutor::free_on_device(executor);
        free_dht(ht);

        return (found == (uint32_t)N_KEYS) ? TEST_SUCCESS : TEST_FAILURE;
    }
}

// ─── Benchmark entry point ───────────────────────────────────────────────────
//
// Parametric insert benchmark used by dynamic_hash_table_benchmark (no sanitizer).
// Caller is responsible for sizing the gallatin pool + executor for n_keys.
//
// For N = 100M starting at cap = 1024 and load factor 75 %, the table goes
// through ~17 doublings and ends at ~134M slots.  Memory use during the
// benchmark (peak):
//   • new keys+values during the largest resize  ≈ 4.3 GB
//   • old keys+values still live during that resize ≈ 2.1 GB
//   • final table after benchmark settles to ≈ 2.1 GB
// Pool of 16-24 GB recommended.
int test_dht_benchmark_inserts(uint64_t n_keys,
                               uint64_t initial_cap,
                               uint64_t pool_bytes,
                               uint32_t n_queues,
                               uint32_t tasks_per_queue,
                               uint64_t blocks_in_pool,
                               uint64_t slots_per_block) {
    reset_dht_allocator(pool_bytes);

    DHT* ht = make_dht(initial_cap);
    if (!ht) return TEST_FAILURE;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (!executor) { free_dht(ht); return TEST_FAILURE; }

    auto ins_flow = flow(executor)
        .for_each(SpawnN{n_keys})
        .recurse(BulkInsertFunctor{ht})
        .reduce(SumReduceU32{});
    auto handle = ins_flow.finalize_with_result().submit(0u);

    auto t0 = std::chrono::high_resolution_clock::now();
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    uint32_t inserted = handle.get();
    double mops = (double)n_keys / secs / 1e6;

    printf("\n=== DHT benchmark ===\n");
    printf("  n_keys             : %llu\n", (unsigned long long)n_keys);
    printf("  initial_cap        : %llu\n", (unsigned long long)initial_cap);
    printf("  load factor target : %.0f%%\n",
           100.0 * (double)DHT::LOAD_NUM / (double)DHT::LOAD_DEN);
    printf("  inserted (counted) : %u\n", inserted);
    printf("  insert wall time   : %.3f s\n", secs);
    printf("  insert throughput  : %.2f Mops/s\n", mops);
    printf("=====================\n\n");

    TestExecutor::free_on_device(executor);
    free_dht(ht);

    return (inserted == (uint32_t)n_keys) ? TEST_SUCCESS : TEST_FAILURE;
}
