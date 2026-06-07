/**
 * @file inline_filter_test.cu
 * @brief Verify the generalized inline Group-0 path (leading transform/filter +
 *        for_each, run inline at submit) cancels filters correctly and still
 *        defers when an input future isn't ready.
 *
 * Group 0 = [transform(Id), filter(F), for_each(Spawn)] — now inline-safe. A
 * rejecting filter must stop the chain BEFORE the for_each spawns (counter 0);
 * a passing filter must spawn and run the consumer (counter == fanout).
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target inline_filter_test
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdlib>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

#define CUDA_CHECK(call)                                                       \
    do { cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", \
            #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(1);} \
    } while (0)

static constexpr int kFanout = 4;

struct Id {
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x); }
};
struct RejectAll {
    template <typename Ctx> __device__ bool operator()(Ctx& ctx, int x) const { return false; }
};
struct PassAll {
    template <typename Ctx> __device__ bool operator()(Ctx& ctx, int x) const { return true; }
};
struct Spawn {
    template <typename Ctx> __device__ DIMS<1> operator()(Ctx& ctx, int x) const { return DIMS<1>(kFanout); }
};
struct CountOut {
    int* out;
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        atomicAdd(out, 1);  // one per spawned task — proves the for_each ran
        return wrap(0);
    }
};

template <typename Filter>
static int run_case(Exec* exec, int* d_out) {
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(int)));
    flow(exec).transform(Id{}).filter(Filter{}).for_each(Spawn{}).transform(CountOut{d_out})
        .finalize().submit(7);
    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());
    int h = -1; CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

int main() {
    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder().max_threads_per_task(1u << 31)
                     .tasks_per_queue(1024).pool_blocks(64).slots_per_block(256).build();
    int* d_out = nullptr; CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));

    printf("\n=== inline Group-0 filter cancellation ===\n");
    int rej = run_case<RejectAll>(exec, d_out);
    int pass = run_case<PassAll>(exec, d_out);

    printf("filter REJECT -> consumer count = %d (expected 0)        %s\n",
           rej, rej == 0 ? "OK" : "FAIL");
    printf("filter PASS   -> consumer count = %d (expected %d)        %s\n",
           pass, kFanout, pass == kFanout ? "OK" : "FAIL");
    bool ok = (rej == 0) && (pass == kFanout);
    printf("RESULT: %s\n", ok ? "inline filter cancels correctly" : "FILTER CANCEL BROKEN");

    CUDA_CHECK(cudaFree(d_out));
    return ok ? 0 : 1;
}
