// pack_wrapper.cu — exercises flow::pack(...) (parlay-style predicate
// compaction), which composes over the existing filter + aggregate operators.
// See docs/design/parlay-primitives.md.

#include "pack_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/utils/dims.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_pack_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ── Functors (explicit return types per project rule) ────────────────────
struct SpawnN {
    int n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(n); }
};

// Each spawned child emits its 1-D coordinate (the child index).
struct EmitIndex {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        auto coords = ctx.get_coords();
        return wrap((int)coords[0]);
    }
};

struct IsEven {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int x) const { return (x % 2) == 0; }
};

// Rejects everything: exercises the empty-collection path (no survivor ever
// reaches the aggregate barrier).
struct AlwaysFalse {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int) const { return false; }
};

struct Doubler {
    template<typename Ctx>
    __device__ int operator()(Ctx&, int x) const { return x * 2; }
};

// Downstream: count the dense survivors in the packed vector.
struct ReadSize {
    int* dest;
    template<typename Ctx, typename Vec>
    __device__ CudaTuple<int> operator()(Ctx&, Vec* vec) const {
        int s = (int)vec->size();
        *dest = s;
        return wrap(s);
    }
};

// Downstream: sum the dense survivors in the packed vector.
struct SumVec {
    long long* dest;
    template<typename Ctx, typename Vec>
    __device__ CudaTuple<int> operator()(Ctx&, Vec* vec) const {
        long long total = 0;
        // pack is sugar over aggregate, which stores each survivor as the
        // functor's CudaTuple<U> return verbatim; unwrap the single element.
        for (uint64_t i = 0; i < vec->size(); ++i) total += (long long)(*vec)[i].template get<0>();
        *dest = total;
        return wrap((int)vec->size());
    }
};

// ── Fixture lifecycle ────────────────────────────────────────────────────
bool andes_init() { return true; }
void andes_close() {}
void init_pack_allocator() { ensure_pack_allocator_initialized(); }
void cleanup_pack_allocator() {}

int test_pack_even(int n) {
    ensure_pack_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return -1;

    int* d_count;
    cudaMalloc(&d_count, sizeof(int));
    cudaMemset(d_count, 0, sizeof(int));

    auto f = flow(executor)
        .for_each(SpawnN{n})
        .transform(EmitIndex{})
        .pack(IsEven{})              // dense ConcurrentVector<int>* of even indices
        .transform(ReadSize{d_count});

    auto finalized = f.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h = -1;
    cudaMemcpy(&h, d_count, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_count);
    TestExecutor::free_on_device(executor);
    return h;
}

long long test_pack_proj_sum(int n) {
    ensure_pack_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return -1;

    long long* d_sum;
    cudaMalloc(&d_sum, sizeof(long long));
    cudaMemset(d_sum, 0, sizeof(long long));

    auto f = flow(executor)
        .for_each(SpawnN{n})
        .transform(EmitIndex{})
        .pack(IsEven{}, Doubler{})   // keep evens, collect 2*index
        .transform(SumVec{d_sum});

    auto finalized = f.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    long long h = -1;
    cudaMemcpy(&h, d_sum, sizeof(long long), cudaMemcpyDeviceToHost);

    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return h;
}

// Empty-collection edge case: pack with an always-false predicate so nothing
// survives. Exercises the aggregate barrier / finalize path with zero elements.
// Expected: a valid empty dense vector → count 0 (and no crash/hang).
int test_pack_none(int n) {
    ensure_pack_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return -1;

    int* d_count;
    cudaMalloc(&d_count, sizeof(int));
    cudaMemset(d_count, 0, sizeof(int));

    auto f = flow(executor)
        .for_each(SpawnN{n})
        .transform(EmitIndex{})
        .pack(AlwaysFalse{})         // nothing survives → empty dense vector
        .transform(ReadSize{d_count});

    auto finalized = f.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h = -1;
    cudaMemcpy(&h, d_count, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_count);
    TestExecutor::free_on_device(executor);
    return h;
}
