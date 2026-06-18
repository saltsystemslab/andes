// partition_wrapper.cu — exercises flow::partition(...) (parlay-style two-way
// predicate split), a first-class collecting operator that forwards both the
// kept and rejected dense vectors. See docs/design/parlay-primitives.md.

#include "partition_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/utils/dims.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_partition_allocator_initialized() {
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

struct Doubler {
    template<typename Ctx>
    __device__ int operator()(Ctx&, int x) const { return x * 2; }
};

// Downstream: report size + sum of both partition vectors.
struct ReadBoth {
    long long* out;  // [kept_size, rej_size, kept_sum, rej_sum]
    template<typename Ctx, typename Vec>
    __device__ CudaTuple<int> operator()(Ctx&, Vec* kept, Vec* rejected) const {
        long long ks = 0, rs = 0;
        uint64_t kn = kept->size();
        uint64_t rn = rejected->size();
        for (uint64_t i = 0; i < kn; ++i) ks += (long long)(*kept)[i];
        for (uint64_t i = 0; i < rn; ++i) rs += (long long)(*rejected)[i];
        out[0] = (long long)kn;
        out[1] = (long long)rn;
        out[2] = ks;
        out[3] = rs;
        return wrap((int)(kn + rn));
    }
};

// ── Fixture lifecycle ────────────────────────────────────────────────────
bool andes_init() { return true; }
void andes_close() {}
void init_partition_allocator() { ensure_partition_allocator_initialized(); }
void cleanup_partition_allocator() {}

bool test_partition_even(int n, long long* out) {
    ensure_partition_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return false;

    long long* d_out;
    cudaMalloc(&d_out, 4 * sizeof(long long));
    cudaMemset(d_out, 0, 4 * sizeof(long long));

    auto f = flow(executor)
        .for_each(SpawnN{n})
        .transform(EmitIndex{})
        .partition(IsEven{})          // kept = evens, rejected = odds
        .transform(ReadBoth{d_out});

    auto finalized = f.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaMemcpy(out, d_out, 4 * sizeof(long long), cudaMemcpyDeviceToHost);

    cudaFree(d_out);
    TestExecutor::free_on_device(executor);
    return true;
}

bool test_partition_even_doubled(int n, long long* out) {
    ensure_partition_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return false;

    long long* d_out;
    cudaMalloc(&d_out, 4 * sizeof(long long));
    cudaMemset(d_out, 0, 4 * sizeof(long long));

    auto f = flow(executor)
        .for_each(SpawnN{n})
        .transform(EmitIndex{})
        .partition(IsEven{}, Doubler{})   // values doubled into both sides
        .transform(ReadBoth{d_out});

    auto finalized = f.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaMemcpy(out, d_out, 4 * sizeof(long long), cudaMemcpyDeviceToHost);

    cudaFree(d_out);
    TestExecutor::free_on_device(executor);
    return true;
}
