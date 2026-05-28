// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "holder_queue_wrapper.h"
#include <andes/core/holder_queue.cuh>
#include <andes/utils/mem_pool.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <vector>

using namespace andes;

struct SimpleTask {
    int id;
    __host__ __device__ SimpleTask(int i = 0) : id(i) {}
};

static __global__ void enqueue_active_kernel(HolderQueue<SimpleTask>* queue, int n_tasks) {
    int tid = threadIdx.x;
    if (tid < n_tasks) {
        queue->enqueue_to_active_queue(SimpleTask(tid));
    }
}

static __global__ void enqueue_passive_kernel(HolderQueue<SimpleTask>* queue, int n_tasks) {
    int tid = threadIdx.x;
    if (tid < n_tasks) {
        queue->enqueue_to_passive_queue(SimpleTask(tid));
    }
}

static __global__ void verify_active_tasks_kernel(HolderQueue<SimpleTask>* queue, int* results, int n_tasks) {
    int tid = threadIdx.x;
    if (tid < n_tasks) {
        SimpleTask task = queue->read_active_task_by_task_id(tid);
        results[tid] = task.id;
    }
}

static __global__ void switch_queue_kernel(HolderQueue<SimpleTask>* queue) {
    if (threadIdx.x == 0) {
        queue->switch_active_queue();
    }
}

static __global__ void reset_queue_kernel(HolderQueue<SimpleTask>* queue, uint32_t queue_id) {
    if (threadIdx.x == 0) {
        queue->reset_queue(queue_id);
    }
}

static __global__ void get_n_tasks_kernel(HolderQueue<SimpleTask>* queue, uint64_t* active_count, uint64_t* passive_count) {
    if (threadIdx.x == 0) {
        *active_count = queue->get_active_n_tasks();
        *passive_count = queue->get_passive_n_tasks();
    }
}

inline void ensure_gallatin_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42); // 8GB
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

int test_holder_queue_enqueue_active() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 32;
    
    ensure_gallatin_allocator();
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    HolderQueue<SimpleTask>* queue;
    cudaMallocHost(&queue, sizeof(HolderQueue<SimpleTask>));
    queue->populate_internally(1000, pool);
    HolderQueue<SimpleTask>* d_queue;
    cudaMalloc(&d_queue, sizeof(HolderQueue<SimpleTask>));
    cudaMemcpy(d_queue, queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyHostToDevice);
    
    enqueue_active_kernel<<<1, n_tasks>>>(d_queue, n_tasks);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_active_tasks_kernel<<<1, n_tasks>>>(d_queue, d_results, n_tasks);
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
    
    cudaFree(d_results);
    cudaMemcpy(queue, d_queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyDeviceToHost);
    queue->free_internally();
    cudaFree(d_queue);
    cudaFreeHost(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_holder_queue_enqueue_passive() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 32;
    
    ensure_gallatin_allocator();
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    HolderQueue<SimpleTask>* queue;
    cudaMallocHost(&queue, sizeof(HolderQueue<SimpleTask>));
    queue->populate_internally(1000, pool);
    HolderQueue<SimpleTask>* d_queue;
    cudaMalloc(&d_queue, sizeof(HolderQueue<SimpleTask>));
    cudaMemcpy(d_queue, queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyHostToDevice);
    
    // Enqueue to passive queue
    enqueue_passive_kernel<<<1, n_tasks>>>(d_queue, n_tasks);
    cudaDeviceSynchronize();
    
    // Switch to make passive active
    switch_queue_kernel<<<1, 1>>>(d_queue);
    cudaDeviceSynchronize();
    
    int* d_results;
    cudaMalloc(&d_results, n_tasks * sizeof(int));
    verify_active_tasks_kernel<<<1, n_tasks>>>(d_queue, d_results, n_tasks);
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
    
    cudaFree(d_results);
    cudaMemcpy(queue, d_queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyDeviceToHost);
    queue->free_internally();
    cudaFree(d_queue);
    cudaFreeHost(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_holder_queue_switch_queues() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 16;
    
    ensure_gallatin_allocator();
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    HolderQueue<SimpleTask>* queue;
    cudaMallocHost(&queue, sizeof(HolderQueue<SimpleTask>));
    queue->populate_internally(1000, pool);
    HolderQueue<SimpleTask>* d_queue;
    cudaMalloc(&d_queue, sizeof(HolderQueue<SimpleTask>));
    cudaMemcpy(d_queue, queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyHostToDevice);
    
    // Enqueue to both queues
    enqueue_active_kernel<<<1, n_tasks>>>(d_queue, n_tasks);
    enqueue_passive_kernel<<<1, n_tasks>>>(d_queue, n_tasks);
    cudaDeviceSynchronize();
    
    uint64_t *d_active_count, *d_passive_count;
    cudaMalloc(&d_active_count, sizeof(uint64_t));
    cudaMalloc(&d_passive_count, sizeof(uint64_t));
    
    // Check counts before switch
    get_n_tasks_kernel<<<1, 1>>>(d_queue, d_active_count, d_passive_count);
    cudaDeviceSynchronize();
    
    uint64_t active_before, passive_before;
    cudaMemcpy(&active_before, d_active_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&passive_before, d_passive_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    // Switch queues
    switch_queue_kernel<<<1, 1>>>(d_queue);
    cudaDeviceSynchronize();
    
    // Check counts after switch
    get_n_tasks_kernel<<<1, 1>>>(d_queue, d_active_count, d_passive_count);
    cudaDeviceSynchronize();
    
    uint64_t active_after, passive_after;
    cudaMemcpy(&active_after, d_active_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&passive_after, d_passive_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    bool success = (active_before == passive_after) && (passive_before == active_after);
    
    cudaFree(d_active_count);
    cudaFree(d_passive_count);
    cudaMemcpy(queue, d_queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyDeviceToHost);
    queue->free_internally();
    cudaFree(d_queue);
    cudaFreeHost(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_holder_queue_reset() {
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    const int n_tasks = 32;
    
    ensure_gallatin_allocator();
    
    andesMemPool<SimpleTask>* pool = andesMemPool<SimpleTask>::generate_on_device(blocks_in_pool, slots_per_block);
    HolderQueue<SimpleTask>* queue;
    cudaMallocHost(&queue, sizeof(HolderQueue<SimpleTask>));
    queue->populate_internally(1000, pool);
    HolderQueue<SimpleTask>* d_queue;
    cudaMalloc(&d_queue, sizeof(HolderQueue<SimpleTask>));
    cudaMemcpy(d_queue, queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyHostToDevice);
    
    // Enqueue tasks
    enqueue_active_kernel<<<1, n_tasks>>>(d_queue, n_tasks);
    cudaDeviceSynchronize();
    
    uint64_t *d_active_count, *d_passive_count;
    cudaMalloc(&d_active_count, sizeof(uint64_t));
    cudaMalloc(&d_passive_count, sizeof(uint64_t));
    
    // Check count before reset
    get_n_tasks_kernel<<<1, 1>>>(d_queue, d_active_count, d_passive_count);
    cudaDeviceSynchronize();
    
    uint64_t count_before;
    cudaMemcpy(&count_before, d_active_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    // Reset active queue (queue 0)
    reset_queue_kernel<<<1, 1>>>(d_queue, 0);
    cudaDeviceSynchronize();
    
    // Check count after reset
    get_n_tasks_kernel<<<1, 1>>>(d_queue, d_active_count, d_passive_count);
    cudaDeviceSynchronize();
    
    uint64_t count_after;
    cudaMemcpy(&count_after, d_active_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    bool success = (count_before == n_tasks) && (count_after == 0);
    
    cudaFree(d_active_count);
    cudaFree(d_passive_count);
    cudaMemcpy(queue, d_queue, sizeof(HolderQueue<SimpleTask>), cudaMemcpyDeviceToHost);
    queue->free_internally();
    cudaFree(d_queue);
    cudaFreeHost(queue);
    andesMemPool<SimpleTask>::free_on_device(pool);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
