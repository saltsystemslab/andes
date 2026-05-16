#include "ctx_allocate_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static bool ctx_alloc_initialized = false;
void ensure_ctx_alloc_init() {
    if (!ctx_alloc_initialized) {
        andes_test_init_global_allocator(512ULL * 1024 * 1024, 42);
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

// for_each that spawns a single BS=4 transform task. The block_reduce /
// block_scan tests below all use this — running the cooperative-group ops
// inside a transform that's spawned via for_each is the path the existing
// BlockTeamSum test uses successfully. A transform with .block<4>() as the
// FIRST task created directly from submit() instead segfaults at runtime
// (the BS=4 worker threads end up with a different layout that breaks
// cooperative-groups dispatch).
struct SpawnOne {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& /*ctx*/, int /*x*/) const {
        return DIMS<1>(1);
    }
};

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
    TestExecutor* executor = TestExecutor::generate_on_device(8, 128, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .for_each(SpawnOne{})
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
    TestExecutor* executor = TestExecutor::generate_on_device(8, 128, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .for_each(SpawnOne{})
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
    // The for_each upstream is required: a multi-thread (BS=4) task created
    // directly from submit() runs through a code path that segfaults when
    // its body calls cooperative_groups::reduce / scan. Spawning the BS=4
    // transform via for_each (even with N=1) routes through the path the
    // existing BlockTeamSum test uses, which is known to work.
    TestExecutor* executor = TestExecutor::generate_on_device(8, 128, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .for_each(SpawnOne{})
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
