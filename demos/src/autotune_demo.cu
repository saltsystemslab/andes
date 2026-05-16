/**
 * @file autotune_demo.cu
 * @brief Demo: autotuning a compute-heavy pipeline
 *
 * Pipeline: spawn 10M tasks -> heavy transform -> lightweight filter -> reduce
 *
 * The transform does iterative computation (benefits from larger blocks for
 * better occupancy/cache behavior). The reduce does atomic adds (smaller
 * blocks reduce contention). Autotuning finds the sweet spot.
 *
 * Run directly:
 *   ./build/demos/autotune_demo
 *
 * Autotune:
 *   python3 scripts/autotune.py \
 *     --build-dir build \
 *     --target autotune_demo \
 *     --run "./build/demos/autotune_demo"
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static constexpr int N_TASKS = 10'000'000;

// Spawn N_TASKS parallel tasks
struct SpawnTasks {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>(N_TASKS);
    }
};

// Heavy compute: iterative hash mixing. Each thread does ~50 iterations.
// Larger block sizes help because threads in the same block share L1 cache
// and the scheduler can hide latency better with more warps.
struct HeavyCompute {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        uint32_t val = (uint32_t)ctx.get_task_id();
        // Iterative mixing — enough work to make block size matter
        for (int i = 0; i < 50; i++) {
            val ^= val << 13;
            val ^= val >> 17;
            val ^= val << 5;
        }
        return wrap((int)(val & 0xFFFF));  // 16-bit result
    }
};

// Filter: keep only values above threshold (roughly half)
struct AboveThreshold {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int val) const {
        return val > 32768;
    }
};

// Simple sum reducer
struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

int main() {
    andes::init_global_allocator(16ULL * 1024 * 1024 * 1024, 42);

    TestExecutor* executor = TestExecutor::generate_on_device(20, 1000000, 10000, 1024);

    // The two tunable operations:
    // - HeavyCompute: try blocks 32-256 (compute-bound, benefits from occupancy)
    // - Reduce: try blocks 32-256 (atomic-bound, smaller may reduce contention)
    //
    // 256 is the default Executor<GpuTaskBase*>::ExecutorBlockSize, so that's
    // the hard upper bound here. Override the executor's block size template
    // arg to push the range higher.
    auto pipeline = flow(executor)
        .for_each(SpawnTasks{})
        .transform(op(HeavyCompute{}).block_range<32, 256>())
        .filter(AboveThreshold{})
        .reduce(op(ReducerWrapper<SumReducer>{}).block_range<32, 256>());

    auto finalized = pipeline.finalize_with_result();

    // Warm up
    {
        auto h = finalized.submit(0);
        executor->launch_tasks();
#ifndef ANDES_TUNE_STOP_AFTER_STEP
        h.get();
#endif
    }

    // Timed run
    auto handle = finalized.submit(0);
    executor->launch_tasks();

#ifndef ANDES_TUNE_STOP_AFTER_STEP
    auto result = handle.get();
    int value = result;
    printf("Result: %d\n", value);
#endif

    TestExecutor::free_on_device(executor);
    return 0;
}
