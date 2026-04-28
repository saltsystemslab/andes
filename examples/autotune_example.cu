/**
 * @file autotune_example.cu
 * @brief Expanded autotuning example with a multi-stage pipeline
 *
 * Pipeline:
 *   1. Spawn 5M tasks
 *   2. Heavy compute transform (tunable: block 1-256)
 *   3. Filter ~50% of values
 *   4. Second transform: bit manipulation (tunable: block 1-256)
 *   5. Reduce sum (tunable: block 1-256)
 *
 * Each tunable stage has different compute characteristics:
 *   - Stage 2: ALU-heavy iterative hash (benefits from occupancy)
 *   - Stage 4: Memory-light bit ops (may prefer smaller blocks)
 *   - Stage 5: Atomic reduce (contention-sensitive)
 *
 * Build and run normally:
 *   cmake --build build --target autotune_example
 *   ./build/examples/autotune_example
 *
 * Autotune:
 *   python3 scripts/autotune.py \
 *     --build-dir build \
 *     --target autotune_example \
 *     --run "./build/examples/autotune_example"
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

static constexpr int N = 1'000'000;

// Stage 1: spawn N parallel tasks
struct SpawnN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>(N);
    }
};

// Stage 2: ALU-heavy iterative hash mixing (~50 iterations)
struct HeavyHash {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        uint32_t v = (uint32_t)ctx.get_task_id();
        for (int i = 0; i < 50; i++) {
            v ^= v << 13;
            v ^= v >> 17;
            v ^= v << 5;
        }
        return wrap((int)(v & 0xFFFF));
    }
};

// Stage 3: filter — keep values above threshold (~50%)
struct KeepLarge {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int val) const {
        return val > 32768;
    }
};

// Stage 4: lightweight bit manipulation
struct BitMangle {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int val) const {
        uint32_t v = (uint32_t)val;
        v = ((v >> 16) ^ v) * 0x45d9f3b;
        v = ((v >> 16) ^ v) * 0x45d9f3b;
        v = (v >> 16) ^ v;
        return wrap((int)(v & 0xFFF));
    }
};

// Stage 5: sum reducer
struct SumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    __device__ static int get_default() { return 0; }
};

int main() {
    andes::init_global_allocator(16ULL * 1024 * 1024 * 1024, 42);

    TestExecutor* executor = TestExecutor::generate_on_device(32, 10000000, 100000, 1024);

    auto pipeline = flow(executor)
        .for_each(SpawnN{})                                          // step 0
        .transform(op(HeavyHash{}).block_range<1, 16>())            // step 1: tunable
        .filter(KeepLarge{}).block_range<1, 16>()                                    // step 2: fuses with step 1
        .transform(op(BitMangle{}).block_range<1, 16>())            // step 3: tunable
        .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 16>());  // step 4: tunable

    auto finalized = pipeline.finalize_with_result();

    // Warm up
        auto h = finalized.submit(0);
        executor->launch_tasks();
        #ifndef ANDES_AUTOTUNE
        h.get();
        #endif

    TestExecutor::free_on_device(executor);
    return 0;
}
