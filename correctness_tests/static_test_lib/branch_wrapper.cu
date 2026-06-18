// branch_wrapper.cu — exercises flow::branch(...) (conditional branching),
// which lowers onto device_subflow. See docs/design/conditional-branching.md.

#include "branch_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_branch_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ── Selectors and arm bodies (explicit return types per project rule) ────
struct EvenOddSelect {
    template<typename Ctx>
    __device__ uint32_t operator()(Ctx&, int x) const { return (x % 2 == 0) ? 0u : 1u; }
};

struct SignSelect {
    template<typename Ctx>
    __device__ uint32_t operator()(Ctx&, int x) const {
        if (x < 0) return 0u;
        if (x == 0) return 1u;
        return 2u;
    }
};

struct MulTen {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x * 10); }
};
struct AddHundred {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x + 100); }
};
struct Negate {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(-x); }
};
struct Const42 {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int) const { return wrap(42); }
};
struct MulTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x * 2); }
};

struct CaptureResultOp {
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { *dest = x; return wrap(x); }
};

// ── Fixture lifecycle ────────────────────────────────────────────────────
bool andes_init() { return true; }
void andes_close() {}
void init_branch_allocator() { ensure_branch_allocator_initialized(); }
void cleanup_branch_allocator() {}

// ── Shared runner for the two-arm even/odd branch ─────────────────────────
static int run_two_arm(int input) {
    ensure_branch_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return -1;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    auto arm_even = flow(executor).transform(MulTen{});       // → int
    auto arm_odd  = flow(executor).transform(AddHundred{});   // → int

    auto host_flow = flow(executor)
        .branch<int>(EvenOddSelect{}, arm_even, arm_odd)
        .transform(CaptureResultOp{d_result});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == value) ? value : -1;
}

int test_branch_two_arms_even(int input) { return run_two_arm(input); }
int test_branch_two_arms_odd(int input)  { return run_two_arm(input); }

int test_branch_three_arms(int input) {
    ensure_branch_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return -1;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    auto arm_neg  = flow(executor).transform(Negate{});
    auto arm_zero = flow(executor).transform(Const42{});
    auto arm_pos  = flow(executor).transform(MulTwo{});

    auto host_flow = flow(executor)
        .branch<int>(SignSelect{}, arm_neg, arm_zero, arm_pos)
        .transform(CaptureResultOp{d_result});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == value) ? value : -1;
}
