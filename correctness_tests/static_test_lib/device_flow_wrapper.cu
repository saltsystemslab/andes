// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "device_flow_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static void ensure_device_flow_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL*1024*1024*1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ============================================================================
// Functors
// ============================================================================

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyByTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x * 2);
    }
};

struct SumReducer {
    int sum = 0;
    bool finalized = false;
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&sum, value);
    }
    __device__ int get_result() const { return sum; }
    __device__ static int default_value() { return 0; }
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

struct GenerateN {
    int n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>(n);
    }
};

struct GetTidPlusOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        return wrap((int)ctx.get_task_id() + 1);
    }
};

// ============================================================================
// Test 1: Device-side flow construction with simple transform
//
// A host-finalized flow spawns a for_each, and inside each task we construct
// a NEW flow on device and submit it. The device-constructed flow does x+1,
// writing to a device array.
// ============================================================================

struct DeviceFlowTransformOp {
    int* output;
    TestExecutor* exec;

    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        int tid = ctx.get_task_id();
        // Construct a flow entirely on device and submit it
        auto f = flow(exec)
            .transform(AddOne{});
        f.submit(ctx.round, tid);  // input = tid, flow does tid+1
        // We can't read the result here (async), so just return tid
        return wrap(tid);
    }
};

// Since flow::submit is fire-and-forget, we need a different approach to
// verify the result. Use device_finalize + submit_with_future instead.
// This test just verifies that device-side flow construction + submit compiles
// and doesn't crash.

static __global__ void device_flow_simple_kernel(TestExecutor* executor, int* result) {
    if (threadIdx.x == 0) {
        auto f = flow(executor)
            .transform(AddOne{})
            .transform(MultiplyByTwo{});
        
        // device_finalize allocates TaskPath on device heap
        auto finalized = f.device_finalize();
        
        // Submit with input 5: (5+1)*2 = 12
        // Fire-and-forget — result captured by CaptureResult in a separate test
        finalized.submit(2, 5);
    }
}

int test_device_flow_simple_transform() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // We just verify it doesn't crash — fire-and-forget
    device_flow_simple_kernel<<<1, 1>>>(executor, d_result);
    cudaDeviceSynchronize();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// ============================================================================
// Test 2: Device-side flow with reduce
//
// Construct a flow on device that does for_each(10) -> get_tid+1 -> reduce(sum)
// Expected: sum(1..10) = 55
// ============================================================================

struct DeviceReduceFlowOp {
    TestExecutor* exec;
    int* output;

    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int) const {
        auto f = flow(exec)
            .for_each(GenerateN{10})
            .transform(GetTidPlusOne{})
            .reduce(SumReducer{});

        auto finalized = f.device_finalize();
        auto* future = DeviceFinalizedFlow<decltype(f), TestExecutor>::template make_future<int>();
        finalized.submit_with_future(ctx.round, future, 0);
        // Can't read future here (async), but we test it in the chaining test
        return wrap();
    }
};

int test_device_flow_with_reduce() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // Build a host flow that triggers device flow construction
    auto host_flow = flow(executor)
        .transform(DeviceReduceFlowOp{executor, d_result});

    auto finalized = host_flow.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// ============================================================================
// Test 3: flow::submit() fire-and-forget from device
//
// Inside a running task, construct a flow and call .submit() directly.
// The flow writes to a device pointer via CaptureResult.
// ============================================================================

struct CaptureResultOp {
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        *dest = x;
        return wrap(x);
    }
};

struct SpawnDeviceFlowOp {
    TestExecutor* exec;
    int* dest;

    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int input) const {
        auto f = flow(exec)
            .transform(AddOne{})
            .transform(CaptureResultOp{dest});
        f.submit(ctx.round, input);
        return wrap();
    }
};

int test_device_flow_submit_fire_and_forget() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // Host flow triggers device flow construction
    // Input 10 -> device flow does 10+1=11 -> capture to d_result
    auto host_flow = flow(executor)
        .transform(SpawnDeviceFlowOp{executor, d_result});

    auto finalized = host_flow.finalize();
    finalized.submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == 11) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 4: device_finalize() + submit_with_future()
//
// Construct a flow on device, finalize it, submit with a future, then
// a continuation task reads the future result and writes to device memory.
// ============================================================================

struct WriteFromFutureOp {
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int value) const {
        *dest = value;
        return wrap();
    }
};

struct SpawnWithFutureOp {
    TestExecutor* exec;
    int* dest;

    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int input) const {
        // Build and finalize a flow on device
        auto f = flow(exec)
            .transform(AddOne{})
            .transform(MultiplyByTwo{});
        auto finalized = f.device_finalize();

        // Allocate future for the result
        auto* future = DeviceFinalizedFlow<decltype(f), TestExecutor>::template make_future<int>();

        // Submit the flow — result will be written to future
        finalized.submit_with_future(ctx.round, future, input);

        // Now submit a second flow that reads from the future
        // The future ptr is passed as an arg — auto-unwrapped when ready
        auto reader = flow(exec)
            .transform(WriteFromFutureOp{dest});
        reader.submit(ctx.round, future);

        return wrap();
    }
};

int test_device_finalize_with_future() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // Input 7 -> device flow does (7+1)*2=16 -> future -> reader writes to d_result
    auto host_flow = flow(executor)
        .transform(SpawnWithFutureOp{executor, d_result});

    auto finalized = host_flow.finalize();
    finalized.submit(7);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == 16) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 5: Chain two device-constructed flows via DeviceFuture
//
// Flow A: x+1 -> future_a
// Flow B: reads future_a -> *2 -> future_b
// Final: reads future_b -> writes to device memory
// Tests the submit-or-defer pattern with dependent futures.
// ============================================================================

struct WriteFutureIntOp {
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int value) const {
        *dest = value;
        return wrap();
    }
};

struct ReadFutureAsIntOp {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int value) const {
        return wrap(value);
    }
};

struct ChainTwoFlowsOp {
    TestExecutor* exec;
    int* dest;

    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int input) const {
        using FlowA = decltype(flow(exec).transform(AddOne{}));
        using FlowB = decltype(flow(exec).transform(ReadFutureAsIntOp{}).transform(MultiplyByTwo{}));

        // Flow A: input -> +1 -> future_a
        auto flow_a = flow(exec).transform(AddOne{});
        auto fin_a = flow_a.device_finalize();
        auto* future_a = DeviceFinalizedFlow<FlowA, TestExecutor>::template make_future<int>();
        fin_a.submit_with_future(ctx.round, future_a, input);

        // Flow B: future_a (auto-unwrapped to int) -> passthrough -> *2 -> future_b
        auto flow_b = flow(exec)
            .transform(ReadFutureAsIntOp{})
            .transform(MultiplyByTwo{});
        auto fin_b = flow_b.device_finalize();
        auto* future_b = DeviceFinalizedFlow<FlowB, TestExecutor>::template make_future<int>();
        fin_b.submit_with_future(ctx.round, future_b, future_a);

        // Reader: future_b (auto-unwrapped to int) -> write to dest
        auto reader = flow(exec).transform(WriteFutureIntOp{dest});
        reader.submit(ctx.round, future_b);

        return wrap();
    }
};

int test_device_flow_chain_two_flows_via_future() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // Input 3 -> flow_a: 3+1=4 -> flow_b: 4*2=8 -> write 8
    auto host_flow = flow(executor)
        .transform(ChainTwoFlowsOp{executor, d_result});

    auto finalized = host_flow.finalize();
    finalized.submit(3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 6: Device-side flow with subflow
//
// Construct a flow on device that contains a subflow.
// Tests that ConstructInjectedTuple works on device for subflow holders.
// ============================================================================

struct SpawnDeviceSubflowOp {
    TestExecutor* exec;
    int* dest;

    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int input) const {
        auto inner = flow(exec).transform(AddOne{});
        auto outer = flow(exec)
            .subflow(inner)
            .transform(CaptureResultOp{dest});
        outer.submit(ctx.round, input);
        return wrap();
    }
};

int test_device_flow_subflow() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // Input 9 -> device subflow: 9+1=10 -> capture
    auto host_flow = flow(executor)
        .transform(SpawnDeviceSubflowOp{executor, d_result});

    auto finalized = host_flow.finalize();
    finalized.submit(9);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == 10) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 7: device_subflow() in a host-finalized flow
//
// Host flow: input -> device_subflow(functor) -> transform(capture)
// The functor constructs a flow on device, submits it with a future, returns
// the future. The host flow's continuation auto-unwraps the future result.
// Input 5 -> device flow does (5+1)*2=12 -> capture to d_result
// ============================================================================

struct MyDeviceSubflowFunctor {
    TestExecutor* exec;

    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec)
            .transform(AddOne{})
            .transform(MultiplyByTwo{});
        auto finalized = f.device_finalize();

        using FlowType = decltype(f);
        auto* future = DeviceFinalizedFlow<FlowType, TestExecutor>::template make_future<int>();
        finalized.submit_with_future(ctx.round, future, x);
        return future;
    }
};

int test_device_subflow_host_flow() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    // Host flow with device_subflow: input -> device work -> capture result
    auto host_flow = flow(executor)
        .device_subflow(MyDeviceSubflowFunctor{executor})
        .transform(CaptureResultOp{d_result});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    // (5+1)*2 = 12
    return (h_result == 12 && value == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 8: device_subflow() with reduce downstream
//
// Host flow: for_each(10) -> device_subflow(each tid+1) -> reduce(sum)
// Each device_subflow returns tid+1, so sum = 1+2+...+10 = 55
// ============================================================================

struct DeviceSubflowPerTask {
    TestExecutor* exec;

    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int) const {
        int val = (int)ctx.get_task_id() + 1;
        
        auto f = flow(exec).transform(AddOne{});
        auto finalized = f.device_finalize();

        using FlowType = decltype(f);
        auto* future = DeviceFinalizedFlow<FlowType, TestExecutor>::template make_future<int>();
        // Submit val-1 so AddOne gives us val
        finalized.submit_with_future(ctx.round, future, val - 1);
        return future;
    }
};

int test_device_subflow_with_reduce() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(10, 10000, 100, 1024);
    if (!executor) return TEST_FAILURE;

    auto host_flow = flow(executor)
        .for_each(GenerateN{10})
        .device_subflow(DeviceSubflowPerTask{executor})
        .reduce(SumReducer{});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);

    // sum(1..10) = 55
    return (value == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 9: device_subflow nested inside a subflow
//
// Host subflow -> device_subflow inside it
// Tests interaction between host-finalized subflow and device_subflow.
// ============================================================================

struct NestedDeviceSubflowFunctor {
    TestExecutor* exec;

    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec).transform(MultiplyByTwo{});
        auto finalized = f.device_finalize();
        using FlowType = decltype(f);
        auto* future = DeviceFinalizedFlow<FlowType, TestExecutor>::template make_future<int>();
        finalized.submit_with_future(ctx.round, future, x);
        return future;
    }
};

int test_device_subflow_nested_in_subflow() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    // Inner: host subflow that contains a device_subflow
    auto inner = flow(executor)
        .transform(AddOne{})
        .device_subflow(NestedDeviceSubflowFunctor{executor});

    // Outer: subflow(inner)
    auto outer = flow(executor)
        .subflow(inner);

    auto finalized = outer.finalize_with_result();
    // Input 3 -> +1=4 -> device *2=8
    auto handle = finalized.submit(3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);
    return (value == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 10: Multiple device_subflows in sequence
//
// device_subflow(+1) -> device_subflow(*2)
// Input 5 -> 6 -> 12
// ============================================================================

struct DeviceSubflowAddOne {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec).transform(AddOne{});
        auto fin = f.device_finalize();
        using FT = decltype(f);
        auto* future = DeviceFinalizedFlow<FT, TestExecutor>::template make_future<int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

struct DeviceSubflowMulTwo {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec).transform(MultiplyByTwo{});
        auto fin = f.device_finalize();
        using FT = decltype(f);
        auto* future = DeviceFinalizedFlow<FT, TestExecutor>::template make_future<int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

int test_device_subflow_sequential() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    auto host_flow = flow(executor)
        .device_subflow(DeviceSubflowAddOne{executor})
        .device_subflow(DeviceSubflowMulTwo{executor});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);
    // (5+1)*2 = 12
    return (value == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 11: device_subflow with for_each AFTER it (fan-out after device work)
//
// device_subflow returns a single int -> for_each fans out -> reduce
// Tests that the continuation correctly feeds into downstream for_each.
// ============================================================================

struct DeviceSubflowReturnN {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        // Just pass through x via a device flow
        auto f = flow(exec).transform(AddOne{});
        auto fin = f.device_finalize();
        using FT = decltype(f);
        auto* future = DeviceFinalizedFlow<FT, TestExecutor>::template make_future<int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

struct GenerateFromInput {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int n) const {
        return DIMS<1>(n);
    }
};

int test_device_subflow_then_for_each() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(10, 10000, 100, 1024);
    if (!executor) return TEST_FAILURE;

    // device_subflow(4 -> 5) -> for_each(5) -> get_tid+1 -> reduce(sum)
    // sum(1..5) = 15
    auto host_flow = flow(executor)
        .device_subflow(DeviceSubflowReturnN{executor})
        .for_each(GenerateFromInput{})
        .transform(GetTidPlusOne{})
        .reduce(SumReducer{});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(4);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);
    // 4+1=5, for_each(5), sum(1..5)=15
    return (value == 15) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 12: Parallel device_subflows via for_each with large fan-out
//
// for_each(100) -> device_subflow(each returns tid+1) -> reduce(sum)
// sum(1..100) = 5050
// Stress test for concurrent device flow construction.
// ============================================================================

struct DeviceSubflowPerTaskLarge {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int) const {
        int val = (int)ctx.get_task_id() + 1;
        auto f = flow(exec).transform(AddOne{});
        auto fin = f.device_finalize();
        using FT = decltype(f);
        auto* future = DeviceFinalizedFlow<FT, TestExecutor>::template make_future<int>();
        fin.submit_with_future(ctx.round, future, val - 1);
        return future;
    }
};

int test_device_subflow_large_fanout() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(15, 100000, 1000, 1024);
    if (!executor) return TEST_FAILURE;

    auto host_flow = flow(executor)
        .for_each(GenerateN{100})
        .device_subflow(DeviceSubflowPerTaskLarge{executor})
        .reduce(SumReducer{});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);
    // sum(1..100) = 5050
    return (value == 5050) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 13: device_subflow with multi-value result
//
// Functor returns DeviceFuture<int, int>*, downstream gets two ints.
// ============================================================================

struct AddAndDouble {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int x) const {
        return wrap(x + 1, x * 2);
    }
};

struct DeviceSubflowMultiValue {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int, int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec).transform(AddAndDouble{});
        auto fin = f.device_finalize();
        using FT = decltype(f);
        auto* future = DeviceFinalizedFlow<FT, TestExecutor>::template make_future<int, int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

struct SumTwoArgs {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int a, int b) const {
        return wrap(a + b);
    }
};

int test_device_subflow_multi_value() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    // Input 5 -> device_subflow returns (6, 10) -> sum = 16
    auto host_flow = flow(executor)
        .device_subflow(DeviceSubflowMultiValue{executor})
        .transform(SumTwoArgs{});

    auto finalized = host_flow.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);
    // 5+1=6, 5*2=10, 6+10=16
    return (value == 16) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test 14: device_subflow fire-and-forget (no downstream)
//
// device_subflow is the last operation. Tests that it works without
// a continuation task.
// ============================================================================

struct DeviceSubflowWriteToPtr {
    TestExecutor* exec;
    int* dest;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec).transform(CaptureResultOp{dest}).transform(AddOne{});
        auto fin = f.device_finalize();
        using FT = decltype(f);
        auto* future = DeviceFinalizedFlow<FT, TestExecutor>::template make_future<int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

int test_device_subflow_no_continuation() {
    ensure_device_flow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    auto host_flow = flow(executor)
        .device_subflow(DeviceSubflowWriteToPtr{executor, d_result});

    auto finalized = host_flow.finalize();
    finalized.submit(42);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    // CaptureResultOp writes 42, then AddOne makes 43 for the future
    return (h_result == 42) ? TEST_SUCCESS : TEST_FAILURE;
}
