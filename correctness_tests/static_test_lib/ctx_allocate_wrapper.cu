// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "ctx_allocate_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

inline void ensure_ctx_alloc_init() {
    static bool ctx_alloc_initialized = false;

    if (!ctx_alloc_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        ctx_alloc_initialized = true;
    }
}

// Allocate from smem, write a value, read it back
struct AllocAndWrite {
    int* output;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        int* ptr = (int*)ctx.allocate(sizeof(int));
        *ptr = input * 2;
        output[0] = *ptr;
        return wrap(*ptr);
    }
};

struct SumReducerU32 {
    __host__ __device__ static uint32_t identity() { return 0; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a + b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicAdd(acc, v); }
};

// int-typed sum reducer for the block_reduce / block_scan tests below.
// cooperative_groups::reduce/scan require the lambda's input and return
// types to match exactly, so we can't drive int values through a uint32_t
// combine.
struct SumReducerInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

int test_ctx_allocate_basic() {
    ensure_ctx_alloc_init();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(AllocAndWrite{d_output})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit(7);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    return (result == 14) ? TEST_SUCCESS : TEST_FAILURE;
}

// Allocate task-scoped global scratch (large enough to escape smem), fill it,
// sum it, return the sum. Lifetime is bounded by the task; the runtime must
// reclaim the buffer at end-of-round via defer_free.
struct AllocScratchAndSum {
    int* output;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        constexpr uint64_t N = 4096;  // 16 KB — too big for the default smem pool
        int* scratch = ctx.template allocate_scratch<int>(N);
        if (scratch == nullptr) return wrap(-1);
        for (uint64_t i = 0; i < N; ++i) scratch[i] = input;
        int sum = 0;
        for (uint64_t i = 0; i < N; ++i) sum += scratch[i];
        output[0] = sum;
        return wrap(sum);
    }
};

int test_ctx_allocate_scratch() {
    ensure_ctx_alloc_init();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(AllocScratchAndSum{d_output})
        .reduce(SumReducerU32{});

    auto handle = f.finalize_with_result().submit(3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    // 4096 entries of 3 each → 12288
    return (result == 12288) ? TEST_SUCCESS : TEST_FAILURE;
}

// reduce_block: each thread in the BS-wide team contributes its block_rank,
// and the team reduces with sum_reducer. For BS=4, expected sum is 0+1+2+3=6.
// Note: returns a raw int (not wrap(int)) — Andes auto-wraps single-value
// transform results in CudaTuple<int> for the downstream reducer.
struct BlockReduceRankSum {
    int* output;
    template<typename Context>
    __device__ int operator()(Context& ctx, int /*x*/) const {
        int my_rank = static_cast<int>(ctx.get_block_rank());
        int team_sum = ctx.template reduce_block<SumReducerInt>(my_rank);
        if (ctx.get_block_rank() == 0) {
            output[0] = team_sum;
        }
        return team_sum;
    }
};

// scan_block (inclusive): for BS=4, each thread contributes its rank.
// Inclusive scan should give thread 0→0, 1→1, 2→3, 3→6 (cumulative sums).
// We write thread 3's value to output; expected 6.
struct BlockScanLastSum {
    int* output;
    template<typename Context>
    __device__ int operator()(Context& ctx, int /*x*/) const {
        int my_rank = static_cast<int>(ctx.get_block_rank());
        int scanned = ctx.template scan_block<SumReducerInt>(my_rank);
        if (ctx.get_block_rank() == 3) {
            output[0] = scanned;
        }
        return scanned;
    }
};

int test_ctx_scan_block() {
    ensure_ctx_alloc_init();
    // n_queues must cover the largest BS in the flow — queue_id =
    // next_pow2_bit(BS), so BS=4 needs n_queues >= 3. Pick 32 (same as
    // AndesParams::n_queues default) to cover any reasonable BS. Undersized
    // queues are caught by an andes_assert in Debug; in Release the bounds
    // check is elided for performance — so size generously.
    TestExecutor* executor = TestExecutor::generate_on_device(32, 128, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(BlockScanLastSum{d_output}).block<4>()
        .reduce(SumReducerInt{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    // Inclusive scan of [0,1,2,3] → thread 3 sees 0+1+2+3 = 6.
    return (result == 6) ? TEST_SUCCESS : TEST_FAILURE;
}

// exclusive_scan_block: thread 0 should see identity (0), thread 1→0,
// thread 2→1, thread 3→3 (cumulative-before). Output is thread 3's value = 3.
struct BlockExclusiveScanLast {
    int* output;
    template<typename Context>
    __device__ int operator()(Context& ctx, int /*x*/) const {
        int my_rank = static_cast<int>(ctx.get_block_rank());
        int scanned = ctx.template exclusive_scan_block<SumReducerInt>(my_rank);
        if (ctx.get_block_rank() == 3) {
            output[0] = scanned;
        }
        return scanned;
    }
};

int test_ctx_exclusive_scan_block() {
    ensure_ctx_alloc_init();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 128, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(BlockExclusiveScanLast{d_output}).block<4>()
        .reduce(SumReducerInt{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    // Exclusive scan of [0,1,2,3] → thread 3 sees 0+1+2 = 3.
    return (result == 3) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_ctx_reduce_block() {
    ensure_ctx_alloc_init();
    // Block size 4 → reduce should produce 0+1+2+3 = 6.
    TestExecutor* executor = TestExecutor::generate_on_device(32, 128, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(BlockReduceRankSum{d_output}).block<4>()
        .reduce(SumReducerInt{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    // Each of the 4 team threads should see 6; thread 0 wrote 6 to output.
    return (result == 6) ? TEST_SUCCESS : TEST_FAILURE;
}

// Two allocations in the same transform
struct AllocTwice {
    int* output;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        int* a = (int*)ctx.allocate(sizeof(int));
        int* b = (int*)ctx.allocate(sizeof(int));
        *a = input;
        *b = input * 3;
        output[0] = *a + *b;
        return wrap(*a + *b);
    }
};

int test_ctx_allocate_multiple() {
    ensure_ctx_alloc_init();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(AllocTwice{d_output})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    // 5 + 5*3 = 20
    return (result == 20) ? TEST_SUCCESS : TEST_FAILURE;
}
