// scan_wrapper.cu — exercises flow::scan(...) / flow::exclusive_scan(...)
// (parlay-style prefix scan), a first-class collecting operator built on the
// aggregate template (collect + second-pass prefix). See
// docs/design/parlay-primitives.md.

#include "scan_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/dims.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_scan_allocator_initialized() {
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

// Each spawned child emits the constant value 1 (so the scan output is
// order-independent: inclusive {1..N}, exclusive {0..N-1}).
struct EmitOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int) const { return wrap(1); }
};

// Downstream: report size + sum of the dense prefixes vector.
struct ReadPrefixes {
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
void init_scan_allocator() { ensure_scan_allocator_initialized(); }
void cleanup_scan_allocator() {}

static bool run_scan(int n, bool exclusive, long long* out_size, long long* out_sum) {
    ensure_scan_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (!executor) return false;

    long long* d_size;
    long long* d_sum;
    cudaMalloc(&d_size, sizeof(long long));
    cudaMalloc(&d_sum, sizeof(long long));
    cudaMemset(d_size, 0, sizeof(long long));
    cudaMemset(d_sum, 0, sizeof(long long));

    if (exclusive) {
        auto f = flow(executor)
            .for_each(SpawnN{n})
            .transform(EmitOne{})
            .exclusive_scan(andes::sum_reducer<int>())   // {0,1,…,N-1}
            .transform(ReadPrefixes{d_size, d_sum});
        auto finalized = f.finalize();
        finalized.submit(0);
        executor->launch_tasks();
    } else {
        auto f = flow(executor)
            .for_each(SpawnN{n})
            .transform(EmitOne{})
            .scan(andes::sum_reducer<int>())              // {1,2,…,N}
            .transform(ReadPrefixes{d_size, d_sum});
        auto finalized = f.finalize();
        finalized.submit(0);
        executor->launch_tasks();
    }
    cudaDeviceSynchronize();

    cudaMemcpy(out_size, d_size, sizeof(long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_sum, d_sum, sizeof(long long), cudaMemcpyDeviceToHost);

    cudaFree(d_size);
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return true;
}

bool test_scan_inclusive_ones(int n, long long* out_size, long long* out_sum) {
    return run_scan(n, /*exclusive=*/false, out_size, out_sum);
}

bool test_scan_exclusive_ones(int n, long long* out_size, long long* out_sum) {
    return run_scan(n, /*exclusive=*/true, out_size, out_sum);
}
