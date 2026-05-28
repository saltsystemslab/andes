// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "task_queue_wrapper.h"
#include <andes/core/task_queue.cuh>
#include <andes/utils/mem_pool.cuh>
#include <cuda_runtime.h>
#include <vector>

using namespace andes;

struct SimpleTask {
    int id;
    __host__ __device__ SimpleTask(int i = 0) : id(i) {}
    __host__ __device__ bool operator==(const SimpleTask& other) const {
        return id == other.id;
    }
};

static __global__ void bulk_enqueue_kernel(InternalTaskQueue<SimpleTask>* queue, SimpleTask* tasks, uint64_t n_tasks) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        queue->add_bulk_tasks(tasks, n_tasks);
    }
}

static __global__ void verify_tasks_kernel(InternalTaskQueue<SimpleTask>* queue, int* results, uint64_t n_tasks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_tasks) {
        SimpleTask task = queue->read_task(tid);
        results[tid] = task.id;
    }
}

static __global__ void concurrent_bulk_enqueue_kernel(InternalTaskQueue<SimpleTask>* queue, SimpleTask* tasks, uint64_t n_tasks_per_thread, int n_threads) {
    int tid = threadIdx.x;
    if (tid < n_threads) {
        queue->add_bulk_tasks(&tasks[tid * n_tasks_per_thread], n_tasks_per_thread);
    }
}

static __global__ void bulk_enqueue_parallel_kernel(InternalTaskQueue<SimpleTask>* queue, SimpleTask* tasks, uint64_t n_tasks) {

    uint64_t __shared__ memory;

    memory = 0;

    __syncthreads();

    queue->add_bulk_tasks_parallel(tasks, n_tasks, &memory);
}

static __global__ void bulk_enqueue_parallel_kernel_multi(InternalTaskQueue<SimpleTask>* queue, SimpleTask* tasks, uint64_t n_tasks, int i) {

    uint64_t __shared__ memory;

    memory = 0;

    __syncthreads();

    queue->add_bulk_tasks_parallel(tasks, i, &memory);


    __syncthreads();

    memory = 0;

    __syncthreads();

    queue->add_bulk_tasks_parallel(&tasks[i], n_tasks-i, &memory);


}

int test_task_queue_bulk_enqueue_single_block() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 32;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_kernel<<<1, 1>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_bulk_enqueue_multiple_blocks() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 200;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_kernel<<<1, 1>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_bulk_enqueue_partial_block() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks_first = 20;
    const uint64_t n_tasks_second = 50;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks_first(n_tasks_first);
    for (int i = 0; i < n_tasks_first; i++) {
        host_tasks_first[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks_first;
    cudaMalloc(&d_tasks_first, n_tasks_first * sizeof(SimpleTask));
    cudaMemcpy(d_tasks_first, host_tasks_first.data(), n_tasks_first * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_kernel<<<1, 1>>>(queue, d_tasks_first, n_tasks_first);
    cudaDeviceSynchronize();
    
    std::vector<SimpleTask> host_tasks_second(n_tasks_second);
    for (int i = 0; i < n_tasks_second; i++) {
        host_tasks_second[i] = SimpleTask(n_tasks_first + i);
    }
    
    SimpleTask* d_tasks_second;
    cudaMalloc(&d_tasks_second, n_tasks_second * sizeof(SimpleTask));
    cudaMemcpy(d_tasks_second, host_tasks_second.data(), n_tasks_second * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_kernel<<<1, 1>>>(queue, d_tasks_second, n_tasks_second);
    cudaDeviceSynchronize();
    
    uint64_t total_tasks = n_tasks_first + n_tasks_second;
    int* d_results;
    cudaMalloc(&d_results, total_tasks * sizeof(int));
    verify_tasks_kernel<<<(total_tasks + 255) / 256, 256>>>(queue, d_results, total_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(total_tasks);
    cudaMemcpy(results.data(), d_results, total_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < total_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks_first);
    cudaFree(d_tasks_second);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_bulk_enqueue_concurrent() {
    const uint64_t blocks_in_pool = 20;
    const uint64_t slots_per_block = 64;
    const int n_threads = 4;
    const uint64_t n_tasks_per_thread = 50;
    const uint64_t total_tasks = n_threads * n_tasks_per_thread;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(total_tasks);
    for (int i = 0; i < total_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, total_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), total_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    concurrent_bulk_enqueue_kernel<<<1, n_threads>>>(queue, d_tasks, n_tasks_per_thread, n_threads);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, total_tasks * sizeof(int));
    verify_tasks_kernel<<<(total_tasks + 255) / 256, 256>>>(queue, d_results, total_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(total_tasks);
    cudaMemcpy(results.data(), d_results, total_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    std::vector<bool> found(total_tasks, false);
    bool success = true;
    for (int i = 0; i < total_tasks; i++) {
        if (results[i] < 0 || results[i] >= total_tasks || found[results[i]]) {
            success = false;
            break;
        }
        found[results[i]] = true;
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}




int test_task_queue_bulk_parallel_single_block() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 32;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_parallel_kernel<<<1, 256>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_bulk_parallel_multiple_blocks() {
    const uint64_t blocks_in_pool = 20;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 200;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_parallel_kernel<<<1, 256>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_bulk_parallel_large_batch() {
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 1000;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 2000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_parallel_kernel<<<1, 256>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_bulk_parallel_multi_round(int offset) {
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 1000;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask>* queue = InternalTaskQueue<SimpleTask>::generate_on_device(1, 2000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_parallel_kernel_multi<<<1, 256>>>(queue, d_tasks, n_tasks, offset);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {

            printf("Mismatch on step %d: %d != %d\n", i, results[i], i);
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Tests for uses_mempool=false
static __global__ void bulk_enqueue_kernel_no_pool(InternalTaskQueue<SimpleTask, false>* queue, SimpleTask* tasks, uint64_t n_tasks) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        queue->add_bulk_tasks(tasks, n_tasks);
    }
}

static __global__ void verify_tasks_kernel_no_pool(InternalTaskQueue<SimpleTask, false>* queue, int* results, uint64_t n_tasks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_tasks) {
        SimpleTask task = queue->read_task(tid);
        results[tid] = task.id;
    }
}

int test_task_queue_no_mempool_single_block() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 32;
    
    // Still need pool for configuration even with uses_mempool=false
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask, false>* queue = InternalTaskQueue<SimpleTask, false>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_kernel_no_pool<<<1, 1>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel_no_pool<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask, false>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_task_queue_no_mempool_multiple_blocks() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const uint64_t n_tasks = 256;
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    InternalTaskQueue<SimpleTask, false>* queue = InternalTaskQueue<SimpleTask, false>::generate_on_device(1, 1000, pool);
    
    std::vector<SimpleTask> host_tasks(n_tasks);
    for (int i = 0; i < n_tasks; i++) {
        host_tasks[i] = SimpleTask(i);
    }
    
    SimpleTask* d_tasks;
    cudaMalloc(&d_tasks, n_tasks * sizeof(SimpleTask));
    cudaMemcpy(d_tasks, host_tasks.data(), n_tasks * sizeof(SimpleTask), cudaMemcpyHostToDevice);
    
    bulk_enqueue_kernel_no_pool<<<1, 1>>>(queue, d_tasks, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_tasks_kernel_no_pool<<<(n_tasks + 255) / 256, 256>>>(queue, d_results, n_tasks);
    cudaDeviceSynchronize();
    
    std::vector<int> results(n_tasks);
    cudaMemcpy(results.data(), d_results, n_tasks * sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = true;
    for (int i = 0; i < n_tasks; i++) {
        if (results[i] != i) {
            success = false;
            break;
        }
    }
    
    cudaFree(d_tasks);
    cudaFree(d_results);
    InternalTaskQueue<SimpleTask, false>::free_on_device(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
