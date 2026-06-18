// flatten_wrapper.cu — exercises flow::flatten(...), the parlay-style fan-in
// dual of for_each: each element contributes a variable-length LocalVector and
// flatten concatenates them into one dense ConcurrentVector. Provided as sugar
// over the aggregate LocalVector path. See docs/design/parlay-primitives.md.

#include "flatten_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/local_vector.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_flatten_allocator_initialized() {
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

// Each spawned child emits its own index i in [0, N).
struct EmitIndex {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        auto coords = ctx.get_coords();
        return wrap((int)coords[0]);
    }
};

// flatten expand: element i contributes a LocalVector of (i % 4) ones, so the
// per-element contribution is small (0..3) and bounded — the realistic flatten
// shape (concatenate MANY small lists). (i%4==0 → empty contribution.) Note:
// get_shared_vector lives in per-block smem, so the requested capacity must
// stay small; sizing it to a global index would overflow smem at scale.
struct ExpandOnes {
    template<typename Ctx>
    __device__ LocalVector<int>* operator()(Ctx& ctx, int i) const {
        int k = i % 4;
        auto* v = ctx.template get_shared_vector<int>(4);
        for (int j = 0; j < k; ++j) v->push_back(1);
        return v;
    }
};

// Downstream: report size + sum of the dense flattened vector (bare int
// elements — the LocalVector path stores value_type, not CudaTuple).
struct ReadFlat {
    long long* d_size;
    long long* d_sum;
    template<typename Ctx, typename Vec>
    __device__ CudaTuple<int> operator()(Ctx&, Vec* vec) const {
        long long total = 0;
        uint64_t n = vec->size();
        for (uint64_t i = 0; i < n; ++i) total += (long long)(*vec)[i];
        *d_size = (long long)n;
        *d_sum = total;
        return wrap((int)n);
    }
};

// ── Fixture lifecycle ────────────────────────────────────────────────────
bool andes_init() { return true; }
void andes_close() {}
void init_flatten_allocator() { ensure_flatten_allocator_initialized(); }
void cleanup_flatten_allocator() {}

bool test_flatten_ones(int n, long long* out_size, long long* out_sum) {
    ensure_flatten_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return false;

    long long* d_size;
    long long* d_sum;
    cudaMalloc(&d_size, sizeof(long long));
    cudaMalloc(&d_sum, sizeof(long long));
    cudaMemset(d_size, 0, sizeof(long long));
    cudaMemset(d_sum, 0, sizeof(long long));

    auto f = flow(executor)
        .for_each(SpawnN{n})
        .transform(EmitIndex{})
        .flatten(ExpandOnes{})       // concatenate per-element variable-length outputs
        .transform(ReadFlat{d_size, d_sum});
    auto finalized = f.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaMemcpy(out_size, d_size, sizeof(long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_sum, d_sum, sizeof(long long), cudaMemcpyDeviceToHost);

    cudaFree(d_size);
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return true;
}
