#include "task_executor_wrapper.h"
#include <andes/core/task_executor.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <andes/utils/global_allocator.cuh>
#include "gallatin_allocator_inst.h"

using namespace andes;

using TestExecutor = Executor<GpuTaskBase*, TestContext>;

static bool allocator_initialized = false;

static void ensure_allocator_initialized_executor_4() {
    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        allocator_initialized = true;
    }
}

// Runs 128M threads; each adds 1 to a shared 64-bit counter.
// Targets the new dispatch_large_tasks_kernel path because
// n_threads_in_task (2^27) >= ANDES_LARGE_TASK_THRESHOLD.
struct LargeChildTask : public GpuTaskBase {
    unsigned long long int* result;

    __host__ __device__ LargeChildTask(unsigned long long int* r = nullptr)
        : GpuTaskBase(128U * 1024U * 1024U), result(r) {}

    __device__ bool run(smem_allocator alloc, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        atomicAdd(result, 1ULL);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// Runs 256 threads; each thread submits one LargeChildTask.
// After this round, 256 tasks with 128M threads each land in the large queue.
struct FanOutTask : public GpuTaskBase {
    unsigned long long int* result;
    TestExecutor* executor;

    __host__ __device__ FanOutTask(unsigned long long int* r = nullptr, TestExecutor* exec = nullptr)
        : GpuTaskBase(256), result(r), executor(exec) {}

    __device__ bool run(smem_allocator alloc, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        LargeChildTask* child = (LargeChildTask*)andes::global_malloc(sizeof(LargeChildTask));
        andes_assert(child != nullptr, "Failed to allocate LargeChildTask\n");
        new (child) LargeChildTask(result);
        executor->submit(child, round);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

__global__ void enqueue_fanout_task(TestExecutor* executor, unsigned long long int* result, uint32_t round) {
    if (threadIdx.x == 0) {
        FanOutTask* task = (FanOutTask*)andes::global_malloc(sizeof(FanOutTask));
        andes_assert(task != nullptr, "Failed to allocate FanOutTask\n");
        new (task) FanOutTask(result, executor);
        executor->submit(task, round);
    }
}

// Double fan-out correctness test:
//   Round 1: 1 FanOutTask with 256 threads → each submits a LargeChildTask
//   Round 2: 256 LargeChildTasks with 128M threads each → dispatched via
//            dispatch_large_tasks_kernel in batches of ANDES_LARGE_TASK_DISPATCH_BATCH
//   Each of the 256 * 128M threads adds 1 to a shared counter.
//   Expected total: 256 * 128M = 34,359,738,368
int test_double_fanout_large_dispatch() {
    ensure_allocator_initialized_executor_4();

    // n_queues=32 to cover queue_id=27 (2^27 = 128M threads per task).
    // tasks_per_queue=512 to hold all 256 large child tasks with headroom.
    const uint32_t n_queues        = 32;
    const uint32_t tasks_per_queue = 512;
    const uint64_t blocks_in_pool  = 100;
    const uint64_t slots_per_block = 64;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    unsigned long long int* d_result;
    cudaMalloc(&d_result, sizeof(unsigned long long int));
    cudaMemset(d_result, 0, sizeof(unsigned long long int));

    enqueue_fanout_task<<<1, 1>>>(executor, d_result, 2);
    cudaDeviceSynchronize();

    executor->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long int h_result = 0;
    cudaMemcpy(&h_result, d_result, sizeof(unsigned long long int), cudaMemcpyDeviceToHost);

    const unsigned long long int expected = 256ULL * 128ULL * 1024ULL * 1024ULL;
    printf("DoubleFanoutLargeDispatch: result=%llu expected=%llu\n", h_result, expected);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == expected) ? TEST_SUCCESS : TEST_FAILURE;
}
