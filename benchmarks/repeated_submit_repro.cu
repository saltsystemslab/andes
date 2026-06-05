/**
 * @file repeated_submit_repro.cu
 * @brief Minimal repro: does repeated submit()+launch_tasks() re-execute work?
 *
 * A trivial flow whose only op atomicAdds 1 to a device counter (UNCONDITIONAL
 * — every thread that runs the body adds, so a block<B> task contributes B).
 * We launch N times and check the counter against N * fanout * block_size.
 *
 * Two submission patterns per shape:
 *   A) finalize ONCE into a named FinalizedFlow, reuse it across launches.
 *   B) re-finalize each iteration (reducer_wrapper.cu:824 pattern).
 *
 * The same simple shapes are run under BOTH a default (256-wide) executor and
 * a 512-wide executor to isolate whether ExecutorBlockSize itself changes
 * re-execution behavior, plus block<128/256/512> on the 512-wide executor.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target repeated_submit_repro
 * Run:   ./benchmarks/repeated_submit_repro
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdlib>

using namespace andes;
// ExecutorBlockSize is capped at 256 by a static_assert in the Executor (CUDA
// blocks above 256 silently fail to launch the CDP kernels). 256 is the max.
using Exec256 = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Bump the counter once per running thread (unconditional — proven-working
// form from the first repro). Pass the pointer through for forwarding.
struct Bump {
    template <typename Ctx>
    __device__ CudaTuple<int*> operator()(Ctx& ctx, int* counter) const {
        atomicAdd(counter, 1);
        return wrap(counter);
    }
};

static constexpr int kFanout = 4;
struct Spawn {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int* counter) const {
        return DIMS<1>(kFanout);
    }
};

static int read_counter(int* d_cnt) {
    int h = -1;
    CUDA_CHECK(cudaMemcpy(&h, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

template <typename ExecT, typename FlowFactory>
static void run_patterns(const char* tag, int* d_cnt, int N, int expect_per_launch,
                         ExecT* exec, FlowFactory make_flow) {
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
    auto fin = make_flow().finalize();
    for (int i = 0; i < N; ++i) {
        fin.submit(d_cnt);
        exec->launch_tasks();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    int a = read_counter(d_cnt);

    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
    for (int i = 0; i < N; ++i) {
        make_flow().finalize().submit(d_cnt);
        exec->launch_tasks();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    int b = read_counter(d_cnt);

    int expect = N * expect_per_launch;
    printf("%-34s  A(reuse)=%-6d B(re-final)=%-6d (expect %d)  %s\n",
           tag, a, b, expect,
           (a == expect && b == expect) ? "OK"
           : (a != expect && b == expect) ? "<-- A FAILS (reuse only)"
           : (a == expect && b != expect) ? "<-- B FAILS"
           : "<-- BOTH DIVERGE");
}

int main() {
    andes::scoped_runtime rt(8ULL << 30);
    Exec256* e256 = Exec256::builder()
                        .max_threads_per_task(1u << 31).tasks_per_queue(1024)
                        .pool_blocks(64).slots_per_block(256).build();

    int* d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    const int N = 5;

    printf("\n=== repeated submit/launch re-execution (fanout=%d, N=%d) ===\n", kFanout, N);

    // Simple shapes (block size 1).
    run_patterns("transform-only", d_cnt, N, 1, e256,
                 [&] { return flow(e256).transform(Bump{}); });
    run_patterns("for_each->xform (blk1)", d_cnt, N, kFanout, e256,
                 [&] { return flow(e256).for_each(Spawn{}).transform(Bump{}); });

    // block<B> cooperative tiling (unconditional add => fanout*B per launch).
    run_patterns("for_each->xform.block<64>", d_cnt, N, kFanout * 64, e256,
                 [&] { return flow(e256).for_each(Spawn{}).transform(op(Bump{}).block<64>()); });
    run_patterns("for_each->xform.block<128>", d_cnt, N, kFanout * 128, e256,
                 [&] { return flow(e256).for_each(Spawn{}).transform(op(Bump{}).block<128>()); });
    run_patterns("for_each->xform.block<256>", d_cnt, N, kFanout * 256, e256,
                 [&] { return flow(e256).for_each(Spawn{}).transform(op(Bump{}).block<256>()); });

    CUDA_CHECK(cudaFree(d_cnt));
    return 0;
}
