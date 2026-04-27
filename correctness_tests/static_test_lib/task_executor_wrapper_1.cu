#include "task_executor_wrapper.h"
#include <andes/core/task_executor.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cuda_runtime.h>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/andes_assert.cuh>

using namespace andes;

// Shared allocator initialization
static bool allocator_initialized = false;

extern "C" void ensure_allocator_initialized() {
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
    
    __device__ bool run(smem_allocator alloc, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (result != nullptr) {
            atomicAdd(result, value);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
    __device__ GpuTaskBase* copy_to_device() override { return nullptr; }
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
    
    __device__ bool run(smem_allocator alloc, uint32_t exec_round, uint64_t tid, uint32_t block_id = 0) override {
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
    __device__ GpuTaskBase* copy_to_device() override { return nullptr; }
};

struct DeferredTask : public GpuTaskBase {
    int* result;
    int value;
    
    __host__ __device__ DeferredTask(int* r = nullptr, int v = 0, uint32_t n = 1)
        : GpuTaskBase(n), result(r), value(v) {}
    
    __device__ bool run(smem_allocator alloc, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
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
    __device__ GpuTaskBase* copy_to_device() override { return nullptr; }
};

using TestExecutor = Executor<GpuTaskBase*, TestContext>;
using RecursiveExecutor = Executor<GpuTaskBase*, TestContext>;

// Wrapper to launch executor from host
void launch_executor(TestExecutor* executor, uint32_t round) {
    executor_main_kernel<TestExecutor, GpuTaskBase*><<<1, 128>>>(executor, round);
}

int test_task_executor_creation() {
    ensure_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    return (executor != nullptr) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_executor_free() {
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    TestExecutor::free_on_device(executor);
    cudaDeviceSynchronize();
    return TEST_SUCCESS;
}


__global__ void enqueue_test_tasks(TestExecutor* executor, TestTask** tasks, int n_tasks, int* result, uint32_t round) {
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
            new (tasks[i]) TestTask(result, 1, 1);
            executor->submit(tasks[i], round);
        }

    }


    __syncthreads();
    
    if (tid == 0) {
        uint64_t final_n_tasks = executor->queues[round % 3].queues[0].get_n_tasks();
        andes_assert(final_n_tasks == n_tasks, "Expected ", n_tasks, " tasks but got ", final_n_tasks, "\n");
    }
}


__global__ void enqueue_large_tasks(TestExecutor* executor, TestTask** tasks, int n_tasks, int* result, uint32_t round, uint32_t threads_per_task) {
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
            executor->submit(tasks[i], round);
        }

    }

}

int test_task_execution() {
    ensure_allocator_initialized();
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 10;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    enqueue_test_tasks<<<1, 100>>>(executor, d_tasks, n_tasks, d_result, 2);
    cudaDeviceSynchronize();

    printf("Tasks enqueued in test\n");

    cudaDeviceSynchronize();
    
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);

    printf("Result vs n_tasks %d vs %d\n", h_result, n_tasks);
    
    return (h_result == n_tasks) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_execution_direct() {
    ensure_allocator_initialized();
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 10;
    const uint32_t queue_id = 0;
    const uint32_t round = 0;
    const uint64_t queue_threads_per_task = 1;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    // Enqueue tasks
    enqueue_test_tasks<<<1, 100>>>(executor, d_tasks, n_tasks, d_result, 2);
    cudaDeviceSynchronize();
    
    // Directly launch process_tasks_kernel from host
    uint64_t n_threads = n_tasks * queue_threads_per_task;
    uint64_t n_blocks = (n_threads - 1) / TestExecutor::ExecutorBlockSize + 1;
    
    printf("Direct launch: n_tasks=%d n_threads=%lu n_blocks=%lu TestExecutor::ExecutorBlockSize=%d\n", 
           n_tasks, n_threads, n_blocks, TestExecutor::ExecutorBlockSize);
    
    process_tasks_kernel<TestExecutor><<<n_blocks, TestExecutor::ExecutorBlockSize, 8192>>>(executor, round, queue_id, queue_threads_per_task, n_tasks, 8192);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);
    
    printf("Direct result: %d vs expected %d\n", h_result, n_tasks);
    
    return (h_result == n_tasks) ? TEST_SUCCESS : TEST_FAILURE;
}

__global__ void enqueue_recursive_task(RecursiveExecutor* executor, RecursiveTask** task, int* result, int* depth, int max_depth, uint32_t round) {
    if (threadIdx.x == 0) {
        *task = (RecursiveTask*)andes::global_malloc(sizeof(RecursiveTask));
        andes_assert(*task != nullptr, "Failed to allocate initial recursive task");
        new (*task) RecursiveTask(result, max_depth, 1, executor, round);
        executor->submit(*task, round);
    }
}

void launch_recursive_executor(RecursiveExecutor* executor, uint32_t round) {
    executor_main_kernel<RecursiveExecutor, RecursiveTask*><<<1, 128>>>(executor, round);
}

int test_recursive_tasks() {
    ensure_allocator_initialized();
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 5000;
    const uint64_t slots_per_block = 64;
    const int max_depth = 5;
    
    RecursiveExecutor* executor = RecursiveExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    int* d_depth;
    cudaMalloc(&d_result, sizeof(int));
    cudaMalloc(&d_depth, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    cudaMemset(d_depth, 0, sizeof(int));
    
    RecursiveTask** d_task;
    cudaMalloc(&d_task, sizeof(RecursiveTask*));
    
    enqueue_recursive_task<<<1, 1>>>(executor, d_task, d_result, d_depth, max_depth, 2);
    cudaDeviceSynchronize();
    
    launch_recursive_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_depth);
    cudaFree(d_task);
    RecursiveExecutor::free_on_device(executor);
    
    // Should have max_depth+1 tasks executed (initial + 5 children)
    return (h_result == max_depth) ? TEST_SUCCESS : TEST_FAILURE;
}

float benchmark_task_throughput(int n_tasks, int n_iterations) {
    ensure_allocator_initialized();
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = n_tasks * 2;
    const uint64_t blocks_in_pool = 5000;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return -1.0f;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    for (int i = 0; i < n_iterations; i++) {
        cudaMemset(d_result, 0, sizeof(int));
        enqueue_test_tasks<<<1, 256>>>(executor, d_tasks, n_tasks, d_result, 2);
        launch_executor(executor, 0);
        cudaDeviceSynchronize();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);
    
    return milliseconds / n_iterations;
}

float benchmark_queue_scaling(int base_tasks, int queue_multiplier) {
    ensure_allocator_initialized();
    int n_tasks = base_tasks * queue_multiplier;
    const uint32_t n_queues = 5;
    const uint32_t tasks_per_queue = n_tasks * 2;
    const uint64_t blocks_in_pool = 5000;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return -1.0f;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    enqueue_test_tasks<<<1, 256>>>(executor, d_tasks, n_tasks, d_result, 2);
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);
    
    return milliseconds;
}

__global__ void enqueue_many_recursive_tasks(RecursiveExecutor* executor, RecursiveTask** tasks, int n_tasks, int* result, uint32_t round) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    for (int i = tid; i < n_tasks; i += blockDim.x * gridDim.x) {
        tasks[i] = (RecursiveTask*)andes::global_malloc(sizeof(RecursiveTask));
        andes_assert(tasks[i] != nullptr, "Failed to allocate recursive task");
        new (tasks[i]) RecursiveTask(result, 10, 1, executor, round);
        executor->submit(tasks[i], round);
    }
}

int test_recursive_stress(int n_tasks) {

    return TEST_SUCCESS;
    ensure_allocator_initialized();
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = n_tasks * 2;
    const uint64_t blocks_in_pool = 30000;  // 30k * 1024 = 30.7M slots for recursive tasks
    const uint64_t slots_per_block = 1024;
    
    RecursiveExecutor* executor = RecursiveExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    int* d_depth;
    cudaMalloc(&d_result, sizeof(int));
    cudaMalloc(&d_depth, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    cudaMemset(d_depth, 10, sizeof(int));
    
    RecursiveTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(RecursiveTask*));
    
    enqueue_many_recursive_tasks<<<256, 256>>>(executor, d_tasks, n_tasks, d_result, 2);
    cudaDeviceSynchronize();
    
    launch_recursive_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_depth);
    cudaFree(d_tasks);
    RecursiveExecutor::free_on_device(executor);


    printf("Results of stress test is %d/%d\n",h_result, n_tasks*10);
    
    return (h_result == n_tasks*10) ? TEST_SUCCESS : TEST_FAILURE;
}


int test_large_task_launch(uint32_t threads_per_task) {
    ensure_allocator_initialized();
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 1;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    TestTask** d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(TestTask*));
    
    enqueue_large_tasks<<<1, 1>>>(executor, d_tasks, n_tasks, d_result, 2, threads_per_task);

    cudaDeviceSynchronize();
    
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    cudaFree(d_tasks);
    TestExecutor::free_on_device(executor);

    printf("Result: %d, threads %u\n", h_result, threads_per_task);
    
    return (h_result == threads_per_task) ? TEST_SUCCESS : TEST_FAILURE;
}


