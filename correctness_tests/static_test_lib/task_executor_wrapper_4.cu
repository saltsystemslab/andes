#include "task_executor_wrapper.h"
#include <andes/core/task_executor.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cuda_runtime.h>
#include <andes/utils/global_allocator.cuh>
#include "gallatin_allocator_inst.h"

using namespace andes;

// Matches the rest of correctness_tests/static_test_lib — single-arg
// Executor<GpuTaskBase*>. The original drop of the patch referenced an
// older two-template-arg form that no longer exists.
using TestExecutor = Executor<GpuTaskBase*>;

static bool allocator_initialized = false;

static void ensure_allocator_initialized_executor_4() {
    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        allocator_initialized = true;
    }
}

// ---------------------------------------------------------------------
// Three large-task variants below exercise the three paths through
// dispatch_large_tasks_kernel:
//
//   LargeChildTask           — run_direct == nullptr (virtual dispatch),
//                              fast_reduce == false. Routes to
//                              process_tasks_kernel_single.
//   LargeChildTaskDevirt     — run_direct != nullptr, fast_reduce == false.
//                              Routes to process_single_task_kernel.
//   LargeChildTaskFastReduce — run_direct != nullptr, fast_reduce == true,
//                              custom launch_custom_kernel override.
//                              Routes to launch_custom_kernel.
//
// All three do 128M atomic increments per task; the fanout dispatches
// 256 tasks; expected total = 256 * 128M = 34,359,738,368.
// ---------------------------------------------------------------------

// Used by LargeChildTaskFastReduce::launch_custom_kernel to actually do
// the work. Mirrors the kernel shape process_single_task_kernel would
// launch for the devirt path, but called from device code (CDP2).
struct LargeChildTaskFastReduce;
__global__ void large_child_fast_reduce_kernel(LargeChildTaskFastReduce* task,
                                               uint64_t n_threads);

// 128M threads, virtual dispatch. (Original wrapper_4 task.)
struct LargeChildTask : public GpuTaskBase {
    unsigned long long int* result;

    __host__ __device__ LargeChildTask(unsigned long long int* r = nullptr)
        : GpuTaskBase(128U * 1024U * 1024U), result(r) {}

    __device__ bool run(smem_allocator, uint32_t, uint64_t, uint32_t = 0) override {
        atomicAdd(result, 1ULL);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// 128M threads, devirtualized dispatch via run_direct. Exercises the
// dispatch_large_tasks_kernel branch that calls process_single_task_kernel.
struct LargeChildTaskDevirt : public GpuTaskBase {
    unsigned long long int* result;

    __host__ __device__ LargeChildTaskDevirt(unsigned long long int* r = nullptr)
        : GpuTaskBase(128U * 1024U * 1024U), result(r) {
        run_direct = &LargeChildTaskDevirt::run_trampoline;
    }

    __device__ bool run(smem_allocator, uint32_t, uint64_t, uint32_t = 0) override {
        atomicAdd(result, 1ULL);
        return true;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator a,
                                          uint32_t r, uint64_t t, uint32_t b) {
        return static_cast<LargeChildTaskDevirt*>(base)->run(a, r, t, b);
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// 128M threads, fast_reduce path. dispatch_large_tasks_kernel calls
// launch_custom_kernel; that override CDP2-launches our own work
// kernel directly. fast_reduce=true here just selects which branch
// of the dispatcher we go through — there's no actual tree reduce.
struct LargeChildTaskFastReduce : public GpuTaskBase {
    unsigned long long int* result;

    __host__ __device__ LargeChildTaskFastReduce(unsigned long long int* r = nullptr)
        : GpuTaskBase(128U * 1024U * 1024U), result(r) {
        run_direct  = &LargeChildTaskFastReduce::run_trampoline;
        fast_reduce = true;
    }

    __device__ bool run(smem_allocator, uint32_t, uint64_t, uint32_t = 0) override {
        // Unused — the fast_reduce path runs launch_custom_kernel instead.
        return true;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator a,
                                          uint32_t r, uint64_t t, uint32_t b) {
        return static_cast<LargeChildTaskFastReduce*>(base)->run(a, r, t, b);
    }

    __device__ void launch_custom_kernel(void* /*executor*/, uint32_t /*round*/,
                                         uint64_t n_logical_tasks,
                                         uint32_t n_blocks,
                                         uint32_t /*smem_bytes*/) override {
        large_child_fast_reduce_kernel<<<n_blocks, 256, 0, cudaStreamFireAndForget>>>(
            this, n_logical_tasks);
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

__global__ void large_child_fast_reduce_kernel(LargeChildTaskFastReduce* task,
                                               uint64_t n_threads) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    atomicAdd(task->result, 1ULL);
}

// 256-thread fan-out, parametric over the child task type so the same
// shape exercises all three large-task paths.
template <typename ChildT>
struct FanOutTaskT : public GpuTaskBase {
    unsigned long long int* result;
    TestExecutor* executor;

    __host__ __device__ FanOutTaskT(unsigned long long int* r = nullptr,
                                    TestExecutor* exec = nullptr)
        : GpuTaskBase(256), result(r), executor(exec) {}

    __device__ bool run(smem_allocator, uint32_t round, uint64_t, uint32_t = 0) override {
        ChildT* child = (ChildT*)andes::global_malloc(sizeof(ChildT));
        andes_assert(child != nullptr, "Failed to allocate ChildT\n");
        new (child) ChildT(result);
        executor->submit(child, round);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

template <typename ChildT>
__global__ void enqueue_fanout_task_T(TestExecutor* executor,
                                      unsigned long long int* result,
                                      uint32_t round) {
    if (threadIdx.x == 0) {
        using FanT = FanOutTaskT<ChildT>;
        FanT* task = (FanT*)andes::global_malloc(sizeof(FanT));
        andes_assert(task != nullptr, "Failed to allocate FanOutTask\n");
        new (task) FanT(result, executor);
        executor->submit(task, round);
    }
}

template <typename ChildT>
static int run_double_fanout_(const char* label) {
    ensure_allocator_initialized_executor_4();

    // n_queues=32 to cover queue_id=27 (2^27 = 128M threads per task).
    // tasks_per_queue=512 holds all 256 large child tasks with headroom.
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

    enqueue_fanout_task_T<ChildT><<<1, 1>>>(executor, d_result, 2);
    cudaDeviceSynchronize();

    executor->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long int h_result = 0;
    cudaMemcpy(&h_result, d_result, sizeof(unsigned long long int),
               cudaMemcpyDeviceToHost);

    const unsigned long long int expected = 256ULL * 128ULL * 1024ULL * 1024ULL;
    printf("DoubleFanoutLargeDispatch[%s]: result=%llu expected=%llu\n",
           label, h_result, expected);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    return (h_result == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_double_fanout_large_dispatch() {
    return run_double_fanout_<LargeChildTask>("virtual");
}

int test_double_fanout_large_dispatch_devirt() {
    return run_double_fanout_<LargeChildTaskDevirt>("devirt");
}

int test_double_fanout_large_dispatch_fast_reduce() {
    return run_double_fanout_<LargeChildTaskFastReduce>("fast_reduce");
}
