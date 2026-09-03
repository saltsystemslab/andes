// pipeline(exec).stage(..).until(..) -- a device-resident iterative algorithm.
// The entire staged loop runs on the GPU under a SINGLE host launch_tasks():
// no per-iteration host<->device sync. Here two stages compute x = (x+1)*2 and
// the pipeline iterates until x >= 100.
#include <andes/andes.cuh>   // pipeline.cuh is pulled in via the umbrella
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x + 1); }
};
struct TimesTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x * 2); }
};
struct Converged {  // until: stop once x >= 100
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x) const { return x >= 100; }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 4096, 128, 128);
    if (!exec) { std::printf("executor build failed\n"); return 1; }

    auto stage1 = flow(exec).transform(AddOne{});    // x -> x+1
    auto stage2 = flow(exec).transform(TimesTwo{});  // x -> x*2

    // One host call drives the whole iteration on-device.
    int result = pipeline(exec)
        .stage(stage1)
        .stage(stage2)
        .until(Converged{})
        .run(0);   // 0 -> 2 -> 6 -> 14 -> 30 -> 62 -> 126 (stop)

    std::printf("pipeline converged to %d (expected 126)\n", result);
    // scoped_runtime owns the executor; no manual free.
    return (result == 126) ? 0 : 1;
}
