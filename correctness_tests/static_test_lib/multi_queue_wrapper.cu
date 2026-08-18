// Re-enabled: MultiQueue is the executor's per-step queue (task_executor.cuh
// uses MultiQueueType queues[3]) and its API has stabilized, so these tests are
// back in the gate.
#include "multi_queue_wrapper.h"
#include <andes/core/multi_queue.cuh>
#include <cuda_runtime.h>
#include <vector>

using namespace andes;

// CUDA test task structure
struct CudaTestTask {
    int id;
    float value;
    
    __host__ __device__ CudaTestTask() : id(0), value(0.0f) {}
    __host__ __device__ CudaTestTask(int i, float v) : id(i), value(v) {}
    __host__ __device__ bool operator==(const CudaTestTask& other) const {
        return id == other.id && value == other.value;
    }
};

// Device kernels
__global__ void enqueue_kernel(MultiQueue<CudaTestTask>* mq, CudaTestTask* tasks, int num_tasks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tasks) {
        mq->enqueue(tasks[tid], 1);
    }
}

__global__ void read_kernel(MultiQueue<CudaTestTask>* mq, CudaTestTask* output, int queue_id, int num_tasks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tasks) {
        output[tid] = mq->read_task_by_id(queue_id, tid);
    }
}

int test_multi_queue_creation() {
    const uint32_t n_queues = 4;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return TEST_SUCCESS;
}

int test_multi_queue_enqueue_single() {
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 10;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 32;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    CudaTestTask test_task(42, 3.14f);
    CudaTestTask* d_task;
    cudaError_t err = cudaMalloc(&d_task, sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(d_task, &test_task, sizeof(CudaTestTask), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_task);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    enqueue_kernel<<<1, 1>>>(mq, d_task, 1);
    err = cudaDeviceSynchronize();
    
    bool success = (err == cudaSuccess);
    
    cudaFree(d_task);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_multi_queue_enqueue_multiple() {
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 8;
    const uint64_t slots_per_block = 64;
    const int num_tasks = 10;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    std::vector<CudaTestTask> host_tasks(num_tasks);
    for (int i = 0; i < num_tasks; ++i) {
        host_tasks[i] = CudaTestTask(i, i * 1.5f);
    }
    
    CudaTestTask* d_tasks;
    cudaError_t err = cudaMalloc(&d_tasks, num_tasks * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(d_tasks, host_tasks.data(), num_tasks * sizeof(CudaTestTask), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    dim3 block(256);
    dim3 grid((num_tasks + block.x - 1) / block.x);
    enqueue_kernel<<<grid, block>>>(mq, d_tasks, num_tasks);
    err = cudaDeviceSynchronize();
    
    bool success = (err == cudaSuccess);
    
    cudaFree(d_tasks);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_multi_queue_read_task() {
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 20;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 32;
    const int num_tasks = 5;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    std::vector<CudaTestTask> host_tasks(num_tasks);
    for (int i = 0; i < num_tasks; ++i) {
        host_tasks[i] = CudaTestTask(i + 100, (i + 1) * 2.5f);
    }
    
    CudaTestTask* d_tasks;
    cudaError_t err = cudaMalloc(&d_tasks, num_tasks * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(d_tasks, host_tasks.data(), num_tasks * sizeof(CudaTestTask), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Enqueue tasks
    dim3 block(256);
    dim3 grid((num_tasks + block.x - 1) / block.x);
    enqueue_kernel<<<grid, block>>>(mq, d_tasks, num_tasks);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Read tasks back
    CudaTestTask* d_output;
    err = cudaMalloc(&d_output, num_tasks * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    read_kernel<<<grid, block>>>(mq, d_output, 0, num_tasks);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        cudaFree(d_output);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    std::vector<CudaTestTask> output_tasks(num_tasks);
    err = cudaMemcpy(output_tasks.data(), d_output, num_tasks * sizeof(CudaTestTask), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        cudaFree(d_output);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    bool success = true;
    for (int i = 0; i < num_tasks; ++i) {
        if (!(output_tasks[i] == host_tasks[i])) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_output);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_multi_queue_thread_counts() {
    const uint32_t n_queues = 4;
    const uint32_t tasks_per_queue = 30;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) {
        printf("ERROR: MultiQueue generation failed\n");
        return TEST_FAILURE;
    }
    
    // Copy queue array to host for verification
    MultiQueue<CudaTestTask> host_mq;
    cudaError_t err = cudaMemcpy(&host_mq, mq, sizeof(MultiQueue<CudaTestTask>), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("ERROR: Failed to copy MultiQueue to host: %s\n", cudaGetErrorString(err));
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    std::vector<InternalTaskQueue<CudaTestTask>> host_queues(n_queues);
    err = cudaMemcpy(host_queues.data(), host_mq.queues, 
                     n_queues * sizeof(InternalTaskQueue<CudaTestTask>), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("ERROR: Failed to copy queues to host: %s\n", cudaGetErrorString(err));
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Verify thread counts follow power-of-2 pattern
    uint32_t expected_threads = 1;
    bool success = true;
    for (uint32_t i = 0; i < n_queues; ++i) {
        printf("Queue %u: expected %u, actual %u\n", i, expected_threads, host_queues[i].threads_per_task);
        if (host_queues[i].threads_per_task != expected_threads) {
            success = false;
            break;
        }
        expected_threads *= 2;
    }
    
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_multi_queue_large_scale() {
    const uint32_t n_queues = 5;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 50;
    const uint64_t slots_per_block = 128;
    const int num_tasks = 500;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    std::vector<CudaTestTask> host_tasks(num_tasks);
    for (int i = 0; i < num_tasks; ++i) {
        host_tasks[i] = CudaTestTask(i, i * 0.1f);
    }
    
    CudaTestTask* d_tasks;
    cudaError_t err = cudaMalloc(&d_tasks, num_tasks * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(d_tasks, host_tasks.data(), num_tasks * sizeof(CudaTestTask), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    dim3 block(256);
    dim3 grid((num_tasks + block.x - 1) / block.x);
    enqueue_kernel<<<grid, block>>>(mq, d_tasks, num_tasks);
    err = cudaDeviceSynchronize();
    
    bool success = (err == cudaSuccess);
    
    cudaFree(d_tasks);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_multi_queue_concurrent_access() {
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 200;
    const uint64_t blocks_in_pool = 20;
    const uint64_t slots_per_block = 64;
    const int num_tasks = 100;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    std::vector<CudaTestTask> host_tasks(num_tasks);
    for (int i = 0; i < num_tasks; ++i) {
        host_tasks[i] = CudaTestTask(i + 1000, i * 3.7f);
    }
    
    CudaTestTask* d_tasks;
    cudaError_t err = cudaMalloc(&d_tasks, num_tasks * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(d_tasks, host_tasks.data(), num_tasks * sizeof(CudaTestTask), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_tasks);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Launch multiple concurrent blocks
    dim3 block(128);
    dim3 grid(8);
    enqueue_kernel<<<grid, block>>>(mq, d_tasks, num_tasks);
    err = cudaDeviceSynchronize();
    
    bool success = (err == cudaSuccess);
    
    cudaFree(d_tasks);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_multi_queue_minimal_config() {
    const uint32_t n_queues = 1;
    const uint32_t tasks_per_queue = 1;
    const uint64_t blocks_in_pool = 1;
    const uint64_t slots_per_block = 1;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    CudaTestTask test_task(999, 99.9f);
    CudaTestTask* d_task;
    cudaError_t err = cudaMalloc(&d_task, sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(d_task, &test_task, sizeof(CudaTestTask), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_task);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    enqueue_kernel<<<1, 1>>>(mq, d_task, 1);
    err = cudaDeviceSynchronize();
    
    bool success = (err == cudaSuccess);
    
    cudaFree(d_task);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

__global__ void enqueue_with_thread_count_kernel(MultiQueue<CudaTestTask>* mq, CudaTestTask task, uint64_t thread_count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        mq->enqueue(task, thread_count);
    }
}

int test_queue_selection_routing() {
    const uint32_t n_queues = 5;  // Support up to 16 threads per task
    const uint32_t tasks_per_queue = 10;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 32;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    // Test thread counts: 1, 2, 4, 8, 16 should go to queues 0, 1, 2, 3, 4
    uint64_t thread_counts[] = {1, 2, 4, 8, 16};
    
    for (int i = 0; i < 5; i++) {
        CudaTestTask task(i, i * 1.0f);
        enqueue_with_thread_count_kernel<<<1, 1>>>(mq, task, thread_counts[i]);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
    }
    
    // Verify tasks can be read from correct queues
    for (int queue_id = 0; queue_id < 5; queue_id++) {
        CudaTestTask* d_output;
        cudaError_t err = cudaMalloc(&d_output, sizeof(CudaTestTask));
        if (err != cudaSuccess) {
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
        
        read_kernel<<<1, 1>>>(mq, d_output, queue_id, 1);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            cudaFree(d_output);
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
        
        CudaTestTask result;
        err = cudaMemcpy(&result, d_output, sizeof(CudaTestTask), cudaMemcpyDeviceToHost);
        cudaFree(d_output);
        
        if (err != cudaSuccess || result.id != queue_id) {
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
    }
    
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return TEST_SUCCESS;
}

int test_multi_queue_memory_pool_sharing() {
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 32;
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) return TEST_FAILURE;
    
    // Copy to host to verify all queues share the same memory pool
    MultiQueue<CudaTestTask> host_mq;
    cudaError_t err = cudaMemcpy(&host_mq, mq, sizeof(MultiQueue<CudaTestTask>), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    std::vector<InternalTaskQueue<CudaTestTask>> host_queues(n_queues);
    err = cudaMemcpy(host_queues.data(), host_mq.queues, 
                     n_queues * sizeof(InternalTaskQueue<CudaTestTask>), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // All queues should share the same memory pool
    bool success = true;
    for (uint32_t i = 0; i < n_queues; ++i) {
        if (host_queues[i].memory_pool != host_mq.memory_pool) {
            success = false;
            break;
        }
    }
    
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
__global__ void parallel_stress_enqueue_kernel_with_iteration(MultiQueue<CudaTestTask>* mq, int items_per_queue, int iteration) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_items = items_per_queue * 2;
    
    if (tid < total_items) {
        if (tid < items_per_queue) {
            // First half goes to queue 0 (1 thread per task)
            int unique_id = iteration * items_per_queue * 2 + tid;
            CudaTestTask task(unique_id, unique_id * 0.1f);
            mq->enqueue(task, 1);
        } else {
            // Second half goes to queue 1 (2 threads per task)
            int unique_id = iteration * items_per_queue * 2 + tid;
            CudaTestTask task(unique_id, unique_id * 0.1f);
            mq->enqueue(task, 2);
        }
    }
}

__global__ void stress_read_kernel_queue0(MultiQueue<CudaTestTask>* mq, CudaTestTask* output, int count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        // Queue 0: 1 thread per task, thread_id = task_id
        output[tid] = mq->read_task_by_id(0, tid);
    }
}

__global__ void stress_read_kernel_queue1(MultiQueue<CudaTestTask>* mq, CudaTestTask* output, int count) {
    int task_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (task_id < count) {
        // Queue 1: 2 threads per task, so thread_id = task_id * 2
        output[task_id] = mq->read_task_by_id(1, task_id * 2);
    }
}

int test_multi_queue_stress_500k() {
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 1000000;  // 1M per queue
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1000;
    const int items_per_queue = 500000;  // 500K items per queue
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) {
        printf("ERROR: MultiQueue generation failed\n");
        return TEST_FAILURE;
    }
    
    // Enqueue 500K items to each queue in parallel using single kernel
    int total_items = items_per_queue * 2;
    dim3 block(256);
    dim3 grid((total_items + block.x - 1) / block.x);
    parallel_stress_enqueue_kernel_with_iteration<<<grid, block>>>(mq, items_per_queue, 0);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Failed parallel enqueue: %s\n", cudaGetErrorString(err));
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Allocate output arrays
    CudaTestTask* d_output0;
    CudaTestTask* d_output1;
    err = cudaMalloc(&d_output0, items_per_queue * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    err = cudaMalloc(&d_output1, items_per_queue * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        cudaFree(d_output0);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Read back all items from both queues using correct thread ID mapping
    stress_read_kernel_queue0<<<grid, block>>>(mq, d_output0, items_per_queue);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Failed to read from queue 0: %s\n", cudaGetErrorString(err));
        cudaFree(d_output0);
        cudaFree(d_output1);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    stress_read_kernel_queue1<<<grid, block>>>(mq, d_output1, items_per_queue);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Failed to read from queue 1: %s\n", cudaGetErrorString(err));
        cudaFree(d_output0);
        cudaFree(d_output1);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Copy results to host for verification
    std::vector<CudaTestTask> host_output0(items_per_queue);
    std::vector<CudaTestTask> host_output1(items_per_queue);
    
    err = cudaMemcpy(host_output0.data(), d_output0, items_per_queue * sizeof(CudaTestTask), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_output0);
        cudaFree(d_output1);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMemcpy(host_output1.data(), d_output1, items_per_queue * sizeof(CudaTestTask), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_output0);
        cudaFree(d_output1);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Verify all items are present (order doesn't matter due to parallel enqueue)
    std::vector<bool> found_queue0(items_per_queue, false);
    std::vector<bool> found_queue1(items_per_queue, false);
    bool success = true;
    
    // Check queue 0 items (IDs 0 to items_per_queue-1)
    for (int i = 0; i < items_per_queue; i++) {
        int id = host_output0[i].id;
        float expected_value = id * 0.1f;
        
        if (id < 0 || id >= items_per_queue) {
            printf("ERROR: Queue 0 item %d has invalid ID %d\n", i, id);
            success = false;
            break;
        }
        
        if (host_output0[i].value != expected_value) {
            printf("ERROR: Queue 0 item %d ID %d has wrong value: expected %f, got %f\n", 
                   i, id, expected_value, host_output0[i].value);
            success = false;
            break;
        }
        
        if (found_queue0[id]) {
            printf("ERROR: Queue 0 duplicate ID %d\n", id);
            success = false;
            break;
        }
        found_queue0[id] = true;
    }
    
    // Check queue 1 items (IDs items_per_queue to 2*items_per_queue-1)
    for (int i = 0; i < items_per_queue && success; i++) {
        int id = host_output1[i].id;
        float expected_value = id * 0.1f;
        
        if (id < items_per_queue || id >= 2 * items_per_queue) {
            printf("ERROR: Queue 1 item %d has invalid ID %d\n", i, id);
            success = false;
            break;
        }
        
        if (host_output1[i].value != expected_value) {
            printf("ERROR: Queue 1 item %d ID %d has wrong value: expected %f, got %f\n", 
                   i, id, expected_value, host_output1[i].value);
            success = false;
            break;
        }
        
        int queue1_index = id - items_per_queue;
        if (found_queue1[queue1_index]) {
            printf("ERROR: Queue 1 duplicate ID %d\n", id);
            success = false;
            break;
        }
        found_queue1[queue1_index] = true;
    }
    
    // Verify all items were found
    if (success) {
        for (int i = 0; i < items_per_queue; i++) {
            if (!found_queue0[i]) {
                printf("ERROR: Queue 0 missing ID %d\n", i);
                success = false;
                break;
            }
            if (!found_queue1[i]) {
                printf("ERROR: Queue 1 missing ID %d\n", i + items_per_queue);
                success = false;
                break;
            }
        }
    }
    
    if (success) {
        printf("SUCCESS: All %d items verified in both queues\n", items_per_queue);
    }
    
    cudaFree(d_output0);
    cudaFree(d_output1);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
__global__ void clear_queue_kernel(MultiQueue<CudaTestTask>* mq, int queue_id, int items_per_queue) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Calculate how many blocks this queue allocated
    uint64_t blocks_per_queue = (items_per_queue + mq->queues[queue_id].memory_pool->slots_per_block - 1) / 
                                mq->queues[queue_id].memory_pool->slots_per_block;
    
    // if (tid < blocks_per_queue) {
    //     mq->queues[queue_id].release_block(tid);
    // }
}

__global__ void count_blocks_kernel(MultiQueue<CudaTestTask>* mq, uint64_t* block_counts, int n_queues) {
    int queue_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (queue_id < n_queues) {
        block_counts[queue_id] = mq->queues[queue_id].count_allocated_blocks();
    }
}

__global__ void reset_queues_kernel(MultiQueue<CudaTestTask>* mq, int n_queues) {
    int queue_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (queue_id < n_queues) {
        mq->queues[queue_id].reset_queue();
    }
}

int test_multi_queue_memory_recycling() {
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 1000000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1000;
    const int items_per_queue = 500000;
    const int iterations = 10;
    const int total_unique_tasks = iterations * items_per_queue * 2; // 10M tasks
    
    MultiQueue<CudaTestTask>* mq = MultiQueue<CudaTestTask>::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    if (mq == nullptr) {
        printf("ERROR: MultiQueue generation failed\n");
        return TEST_FAILURE;
    }
    
    // Allocate device memory for block counts and task verification
    uint64_t* d_block_counts;
    CudaTestTask* d_output0;
    CudaTestTask* d_output1;
    
    cudaError_t err = cudaMalloc(&d_block_counts, n_queues * sizeof(uint64_t));
    if (err != cudaSuccess) {
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMalloc(&d_output0, items_per_queue * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        cudaFree(d_block_counts);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    err = cudaMalloc(&d_output1, items_per_queue * sizeof(CudaTestTask));
    if (err != cudaSuccess) {
        cudaFree(d_block_counts);
        cudaFree(d_output0);
        MultiQueue<CudaTestTask>::free_on_device(mq);
        return TEST_FAILURE;
    }
    
    // Track all unique task IDs across iterations
    std::vector<bool> found_tasks(total_unique_tasks, false);
    
    dim3 block(256);
    dim3 grid_enqueue((items_per_queue * 2 + block.x - 1) / block.x);
    dim3 grid_clear((500 + block.x - 1) / block.x);
    dim3 grid_read((items_per_queue + block.x - 1) / block.x);
    
    for (int iter = 0; iter < iterations; iter++) {
        printf("Iteration %d: Allocating unique tasks...\n", iter);
        
        // Allocate 500K unique items to each queue
        parallel_stress_enqueue_kernel_with_iteration<<<grid_enqueue, block>>>(mq, items_per_queue, iter);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("ERROR: Failed allocation in iteration %d: %s\n", iter, cudaGetErrorString(err));
            cudaFree(d_block_counts);
            cudaFree(d_output0);
            cudaFree(d_output1);
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
        
        // Read back and verify tasks
        stress_read_kernel_queue0<<<grid_read, block>>>(mq, d_output0, items_per_queue);
        stress_read_kernel_queue1<<<grid_read, block>>>(mq, d_output1, items_per_queue);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("ERROR: Failed reading in iteration %d: %s\n", iter, cudaGetErrorString(err));
            cudaFree(d_block_counts);
            cudaFree(d_output0);
            cudaFree(d_output1);
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
        
        // Copy to host and verify uniqueness
        std::vector<CudaTestTask> host_output0(items_per_queue);
        std::vector<CudaTestTask> host_output1(items_per_queue);
        
        err = cudaMemcpy(host_output0.data(), d_output0, items_per_queue * sizeof(CudaTestTask), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            cudaFree(d_block_counts);
            cudaFree(d_output0);
            cudaFree(d_output1);
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
        
        err = cudaMemcpy(host_output1.data(), d_output1, items_per_queue * sizeof(CudaTestTask), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            cudaFree(d_block_counts);
            cudaFree(d_output0);
            cudaFree(d_output1);
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
        
        // Verify all tasks are unique and correct
        for (int i = 0; i < items_per_queue; i++) {
            // Check queue 0 task
            int id0 = host_output0[i].id;
            if (id0 < 0 || id0 >= total_unique_tasks) {
                printf("ERROR: Iteration %d, Queue 0 invalid ID %d (out of range)\n", iter, id0);
                cudaFree(d_block_counts);
                cudaFree(d_output0);
                cudaFree(d_output1);
                MultiQueue<CudaTestTask>::free_on_device(mq);
                return TEST_FAILURE;
            }
            if (found_tasks[id0]) {
                printf("ERROR: Iteration %d, Queue 0 duplicate ID %d (expected range %d-%d)\n", 
                       iter, id0, iter * items_per_queue * 2, (iter + 1) * items_per_queue * 2 - 1);
                cudaFree(d_block_counts);
                cudaFree(d_output0);
                cudaFree(d_output1);
                MultiQueue<CudaTestTask>::free_on_device(mq);
                return TEST_FAILURE;
            }
            if (host_output0[i].value != id0 * 0.1f) {
                printf("ERROR: Iteration %d, Queue 0 ID %d wrong value: expected %f, got %f\n", 
                       iter, id0, id0 * 0.1f, host_output0[i].value);
                cudaFree(d_block_counts);
                cudaFree(d_output0);
                cudaFree(d_output1);
                MultiQueue<CudaTestTask>::free_on_device(mq);
                return TEST_FAILURE;
            }
            found_tasks[id0] = true;
            
            // Check queue 1 task
            int id1 = host_output1[i].id;
            if (id1 < 0 || id1 >= total_unique_tasks) {
                printf("ERROR: Iteration %d, Queue 1 invalid ID %d (out of range)\n", iter, id1);
                cudaFree(d_block_counts);
                cudaFree(d_output0);
                cudaFree(d_output1);
                MultiQueue<CudaTestTask>::free_on_device(mq);
                return TEST_FAILURE;
            }
            if (found_tasks[id1]) {
                printf("ERROR: Iteration %d, Queue 1 duplicate ID %d\n", iter, id1);
                cudaFree(d_block_counts);
                cudaFree(d_output0);
                cudaFree(d_output1);
                MultiQueue<CudaTestTask>::free_on_device(mq);
                return TEST_FAILURE;
            }
            if (host_output1[i].value != id1 * 0.1f) {
                printf("ERROR: Iteration %d, Queue 1 ID %d wrong value: expected %f, got %f\n", 
                       iter, id1, id1 * 0.1f, host_output1[i].value);
                cudaFree(d_block_counts);
                cudaFree(d_output0);
                cudaFree(d_output1);
                MultiQueue<CudaTestTask>::free_on_device(mq);
                return TEST_FAILURE;
            }
            found_tasks[id1] = true;
        }
        
        printf("Iteration %d: Verified 1M unique tasks, clearing...\n", iter);
        
        // Clear both queues
        clear_queue_kernel<<<grid_clear, block>>>(mq, 0, items_per_queue);
        clear_queue_kernel<<<grid_clear, block>>>(mq, 1, items_per_queue);
        reset_queues_kernel<<<1, n_queues>>>(mq, n_queues);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("ERROR: Failed clearing in iteration %d: %s\n", iter, cudaGetErrorString(err));
            cudaFree(d_block_counts);
            cudaFree(d_output0);
            cudaFree(d_output1);
            MultiQueue<CudaTestTask>::free_on_device(mq);
            return TEST_FAILURE;
        }
    }
    
    printf("SUCCESS: Verified all %d unique tasks across %d iterations\n", total_unique_tasks, iterations);
    
    cudaFree(d_block_counts);
    cudaFree(d_output0);
    cudaFree(d_output1);
    MultiQueue<CudaTestTask>::free_on_device(mq);
    return TEST_SUCCESS;
}
