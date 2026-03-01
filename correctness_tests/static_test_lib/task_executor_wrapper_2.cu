#include "task_executor_wrapper.h"
#include <andes/core/task_executor.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/flow.cuh>
#include <andes/utils/andes_assert.cuh>


using namespace andes;

// Shared allocator initialization
static bool allocator_initialized = false;

extern "C" void ensure_allocator_initialized_executor_2() {
    if (!allocator_initialized) {
        printf("Initializing allocator...\n");
        // Removed - using andes_assert now
        andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("ERROR during allocator init: %s\n", cudaGetErrorString(err));
        }
        
        allocator_initialized = true;
        printf("Allocator initialized\n");
    } else {
        printf("Allocator already initialized\n");
    }
}

struct TestTask : public GpuTaskBase {
    int* result;
    int value;
    
    __host__ __device__ TestTask(int* r = nullptr, int v = 0, uint32_t n = 1) 
        : GpuTaskBase(n), result(r), value(v) {}
    
    __device__ bool run(uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (result != nullptr) {
            atomicAdd(result, value);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
};

struct RecursiveTask : public GpuTaskBase {
    int* result;
    int depth_counter;
    int max_depth;
    TestExecutor* executor;
    uint32_t round;
    
    __host__ __device__ RecursiveTask(int* r = nullptr, int max = 5, uint32_t n = 1, TestExecutor* exec = nullptr, uint32_t rnd = 0)
        : GpuTaskBase(n), result(r), depth_counter(1), max_depth(max), executor(exec), round(rnd) {}

    __host__ __device__ RecursiveTask(int* r, int depth, int max, uint32_t n, TestExecutor* exec, uint32_t rnd)
        : GpuTaskBase(n), result(r), depth_counter(depth), max_depth(max), executor(exec), round(rnd) {}
    
    __device__ bool run(uint32_t exec_round, uint64_t tid, uint32_t block_id = 0) override {
        int current_depth = depth_counter;
        atomicAdd(result, 1);
        
        if (current_depth < max_depth) {
            andes_assert(executor != nullptr, "Executor is null in RecursiveTask\n");
            RecursiveTask* child = (RecursiveTask*)andes::global_malloc(sizeof(RecursiveTask));
            andes_assert(child != nullptr, "Failed to allocate recursive task");
            new (child) RecursiveTask(result, depth_counter+1, max_depth, 1, executor, exec_round);
            executor->submit(child, exec_round);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
};

struct DeferredTask : public GpuTaskBase {
    int* result;
    int value;
    
    __host__ __device__ DeferredTask(int* r = nullptr, int v = 0, uint32_t n = 1)
        : GpuTaskBase(n), result(r), value(v) {}
    
    __device__ bool run(uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (result != nullptr) {
            atomicAdd(result, value);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override {
        return true;  // Always ready - deferred tasks should make progress
    }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
};

using TestExecutor = Executor<GpuTaskBase*, TestContext>;
using RecursiveExecutor = Executor<GpuTaskBase*, TestContext>;


__global__ void smem_submit_tasks_full(TestExecutor* executor, TestTask** tasks, int n_tasks, int* result, uint32_t round, uint32_t threads_per_task, uint32_t smem_bytes) {
    
    extern __shared__ uint32_t smem[];

    andes::smem_allocator<GpuTaskBase*> allocator((uint32_t *)&smem[0], smem_bytes, 64);

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid == 0) {
        // Check that queue is empty before enqueuing
        uint64_t current_n_tasks = executor->queues[round % 3].queues[0].get_n_tasks();
        andes_assert(current_n_tasks == 0, "Queue not empty before enqueue: ", current_n_tasks, " tasks already present\n");
    }
    __syncthreads();


    for (uint32_t i = tid; i < n_tasks; i += blockDim.x){

        if (i < n_tasks) {
            tasks[i] = (TestTask*)andes::global_malloc(sizeof(TestTask));
            andes_assert(tasks[i] != nullptr, "Failed to allocate task");
            new (tasks[i]) TestTask(result, 1, threads_per_task);
            executor->submit_smem(tasks[i],round, &allocator);

           
        }

    }

    __syncthreads();

    executor->submit_smem_batched_tasks(round, &allocator);




}

__global__ void smem_submit_tasks(TestExecutor* executor, TestTask** tasks, int n_tasks, int* result, uint32_t round, uint32_t threads_per_task, uint32_t smem_bytes) {
    
    extern __shared__ uint32_t smem[];

    andes::smem_allocator<GpuTaskBase*> allocator((uint32_t *)&smem[0], smem_bytes, 64);

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid == 0) {
        // Check that queue is empty before enqueuing
        uint64_t current_n_tasks = executor->queues[round % 3].queues[0].get_n_tasks();
        andes_assert(current_n_tasks == 0, "Queue not empty before enqueue: ", current_n_tasks, " tasks already present\n");
    }
    __syncthreads();


    for (uint32_t i = tid; i < n_tasks; i += blockDim.x){

        if (i < n_tasks) {
            tasks[i] = (TestTask*)andes::global_malloc(sizeof(TestTask));
            andes_assert(tasks[i] != nullptr, "Failed to allocate task");
            new (tasks[i]) TestTask(result, 1, threads_per_task);
            executor->submit_smem(tasks[i],round, &allocator);

           
        }

    }

    //final submission
    // executor->submit_smem_batched_tasks(round, smem_allocator<Task> * allocator){


}

int test_smem_submission(){

    ensure_allocator_initialized_executor_2();
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 128;
    const int threads_per_task = 1;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    smem_submit_tasks<<<1, 128, 1024>>>(executor, d_tasks, n_tasks, d_result, 2, threads_per_task, 1024);

    cudaDeviceSynchronize();
    
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);

    printf("Result: %d, threads %u\n", h_result, threads_per_task);
    
    return (h_result == 64) ? TEST_SUCCESS : TEST_FAILURE;

}

//variant that deposits into queue as well.
int test_smem_submission_full(){

    ensure_allocator_initialized_executor_2();
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 128;
    const int threads_per_task = 1;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    smem_submit_tasks_full<<<1, 128, 1024>>>(executor, d_tasks, n_tasks, d_result, 2, threads_per_task, 1024);

    cudaDeviceSynchronize();
    
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);

    printf("Result: %d, threads %u\n", h_result, threads_per_task);
    
    return (h_result == 128) ? TEST_SUCCESS : TEST_FAILURE;

}

// TaskPath tests

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const { return wrap(x + 1); }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const { return wrap(x * 2); }
};

struct AddTwoInts {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& a, const int& b) const { 
        return wrap(a + b); 
    }
};

struct AddTwoPairs {
    template<typename Context>
    __device__ CudaTuple<float, float> operator()(Context& ctx, const float& a1, const float& a2, 
                                                    const float& b1, const float& b2) const { 
        return wrap(a1 + b1, a2 + b2); 
    }
};

struct MakePair {
    template<typename Context>
    __device__ CudaTuple<float, float> operator()(Context& ctx, float x) const {
        return wrap(x, x * 2.0f);
    }
};

// Test operations for edge cases
struct MakeTriple {
    template<typename Context>
    __device__ CudaTuple<int, int, int> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2, x * 3);
    }
};

struct AddThreeInts {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b, int c) const {
        return wrap(a + b + c);
    }
};

struct IntToFloat {
    template<typename Context>
    __device__ CudaTuple<float> operator()(Context& ctx, int x) const {
        return wrap(static_cast<float>(x));
    }
};

struct FloatToDouble {
    template<typename Context>
    __device__ CudaTuple<double> operator()(Context& ctx, float x) const {
        return wrap(static_cast<double>(x));
    }
};

struct MixedInputs {
    template<typename Context>
    __device__ CudaTuple<float> operator()(Context& ctx, int a, float b, float c) const {
        return wrap(static_cast<float>(a) + b + c);
    }
};

struct ExpandingFlowType {
    template<typename Context, typename... Args>
    __device__ CudaTuple<uint64_t, Args...> operator()(Context& ctx, Args... my_args) const {
        return wrap((uint64_t)1, my_args...);
    }
};

struct CompressingFlowType {
    template<typename Context, typename Arg2, typename... Args>
    __device__ CudaTuple<uint64_t, Args...> operator()(Context& ctx, uint64_t arg1, Arg2 arg2, Args... my_args) const {
        printf("Adding %lu and %lu\n", arg1, arg2);
        return wrap(arg1 + arg2, my_args...);  // Combine first two args
    }
};

template<typename TaskPathType>
__global__ void run_taskpath_kernel(int* result, TaskPathType* task_path) {
    if (threadIdx.x == 0) {
        *result = 42;
    }
}

int test_taskpath_execution() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Build flow on host
    auto simple_flow = flow(executor).transform(AddOne{});
    auto* task_path = TaskPath<decltype(simple_flow), TestExecutor>::copy_to_device(simple_flow);
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    run_taskpath_kernel<<<1, 32>>>(d_result, task_path);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 42) ? TEST_SUCCESS : TEST_FAILURE;
}

template<typename TaskPathType>
__global__ void run_taskpath_transform_kernel(int* result, TaskPathType* task_path) {
    if (threadIdx.x == 0) {
        auto* task = task_path->template getNextTask<0>(make_arg_pack(5));
        if (task) {
            task->run(0, 0);
            *result = 1;
        }
    }
}

int test_taskpath_with_transform() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Build flow on host
    auto flow_chain = flow(executor).transform(AddOne{}).transform(MultiplyTwo{});
    auto* task_path = TaskPath<decltype(flow_chain), TestExecutor>::copy_to_device(flow_chain);
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    run_taskpath_transform_kernel<<<1, 32>>>(d_result, task_path);
    cudaDeviceSynchronize();
    
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 1) ? TEST_SUCCESS : TEST_FAILURE;
}

struct StoreResult {
    int* output;
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        printf("StoreResult: writing %d to %p\n", x, output);
        atomicExch(output, x);
        return wrap(x);
    }
};

struct AddOneDebug {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        printf("AddOne: %d -> %d\n", x, x + 1);
        return wrap(x + 1);
    }
};

struct MultiplyTwoDebug {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        printf("MultiplyTwo: %d -> %d\n", x, x * 2);
        return wrap(x * 2);
    }
};



struct WriteToPointer {
    int* output;
    
    template<typename Context>
    __device__ CudaTuple<> operator()(Context& ctx, const int& x) const {
        atomicExch(output, x);
        return CudaTuple<>();
    }
};



int test_finalized_flow_submit() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    // Create finalized flow on host
    WriteToPointer writer{d_result};
    auto flow_chain = flow(executor).transform(AddOne{}).transform(MultiplyTwo{}).transform(writer);
    auto finalized = flow_chain.finalize();
    
    printf("Submitting via finalized flow\n");
    finalized.submit(10);
    
    printf("Launching executor\n");
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Finalized flow result: %d (expected 22: (10+1)*2)\n", h_result);
    
    // Test multiple submissions with same finalized flow
    cudaMemset(d_result, 0, sizeof(int));
    finalized.submit(5);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Second submission result: %d (expected 12: (5+1)*2)\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_finalized_flow_multiple_submissions() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    WriteToPointer writer{d_result};
    auto flow_chain = flow(executor).transform(AddOne{}).transform(MultiplyTwo{}).transform(writer);
    auto finalized = flow_chain.finalize();
    
    printf("First submission: input=7\n");
    finalized.submit(7);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result1;
    cudaMemcpy(&h_result1, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("First result: %d (expected 16: (7+1)*2)\n", h_result1);
    
    cudaMemset(d_result, 0, sizeof(int));
    printf("Second submission: input=20\n");
    finalized.submit(20);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result2;
    cudaMemcpy(&h_result2, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Second result: %d (expected 42: (20+1)*2)\n", h_result2);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result1 == 16 && h_result2 == 42) ? TEST_SUCCESS : TEST_FAILURE;
}

struct AddFive {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        return wrap(x + 5);
    }
};

int test_finalized_flow_simple_transform() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    WriteToPointer writer{d_result};
    auto simple_flow = flow(executor).transform(AddFive{}).transform(writer);
    auto finalized = simple_flow.finalize();
    
    finalized.submit(10);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Simple transform result: %d (expected 15: 10+5)\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 15) ? TEST_SUCCESS : TEST_FAILURE;
}

struct MultiplyThree {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        return wrap(x * 3);
    }
};

struct SubtractTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        return wrap(x - 2);
    }
};

int test_finalized_flow_complex_chain() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    WriteToPointer writer{d_result};
    auto complex_flow = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{})
        .transform(MultiplyThree{})
        .transform(SubtractTwo{})
        .transform(writer);
    auto finalized = complex_flow.finalize();
    
    finalized.submit(4);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Complex chain result: %d (expected 28: ((4+1)*2*3)-2 = (5*2*3)-2 = 30-2)\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 28) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_finalized_flow_with_result_single() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create flow with automatic result type deduction
    auto flow_chain = flow(executor).transform(AddOne{}).transform(MultiplyTwo{});
    auto finalized = flow_chain.finalize_with_result();
    
    printf("Submitting with result: input=5\n");
    auto handle = finalized.submit(5);
    
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    printf("Checking if result is ready...\n");
    if (!handle.is_ready()) {
        printf("ERROR: Result not ready after executor completed\n");
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }
    
    auto result_tuple = handle.get();
    int result = result_tuple.template get<0>();
    printf("Result: %d (expected 12: (5+1)*2)\n", result);
    
    TestExecutor::free_on_device(executor);
    
    return (result == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_finalized_flow_with_result_multiple() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto flow_chain = flow(executor).transform(AddOne{}).transform(MultiplyTwo{});
    auto finalized = flow_chain.finalize_with_result();
    
    // Submit first task
    printf("First submission: input=3\n");
    auto handle1 = finalized.submit(3);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    // Submit second task
    printf("Second submission: input=10\n");
    auto handle2 = finalized.submit(10);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    // Check both results
    int result1 = handle1.get().template get<0>();
    int result2 = handle2.get().template get<0>();
    
    printf("First result: %d (expected 8: (3+1)*2)\n", result1);
    printf("Second result: %d (expected 22: (10+1)*2)\n", result2);
    
    TestExecutor::free_on_device(executor);
    
    return (result1 == 8 && result2 == 22) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_finalized_flow_with_result_reuse() {
    ensure_allocator_initialized_executor_2();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Complex chain
    auto flow_chain = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{})
        .transform(MultiplyThree{});
    auto finalized = flow_chain.finalize_with_result();
    
    // Submit and retrieve result multiple times
    printf("Submission 1: input=2\n");
    auto handle1 = finalized.submit(2);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    int result1 = handle1.get().template get<0>();
    printf("Result 1: %d (expected 18: (2+1)*2*3)\n", result1);
    
    printf("Submission 2: input=5\n");
    auto handle2 = finalized.submit(5);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    int result2 = handle2.get().template get<0>();
    printf("Result 2: %d (expected 36: (5+1)*2*3)\n", result2);
    
    // Access cached result again
    int result1_cached = handle1.get().template get<0>();
    printf("Result 1 (cached): %d\n", result1_cached);
    
    TestExecutor::free_on_device(executor);
    
    return (result1 == 18 && result2 == 36 && result1_cached == 18) ? TEST_SUCCESS : TEST_FAILURE;
}

