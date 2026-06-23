// ws_profile_probe.cu — localize WHERE the WorkStealingExecutor megakernel's
// ~2.5ms-per-launch spin goes (nsys showed it's kernel-execution, not launch).
// Build with -DANDES_WS_PROFILE=ON: launch_tasks() prints, per launch,
//   idle_iters             — empty-fetch idle loop iterations (leader-counted)
//   idle_while_outstanding — of those, how many had outstanding_tasks>0
//   max_block_cycles       — max megakernel run cycles over blocks (≈ the spin)
// If idle_while_outstanding ≈ idle_iters -> the spin is the finalize/pending-drain
// handshake holding outstanding>0 (fix the drain latency). If ≈0 -> the spin is
// post-drain termination/steal-sweep (fix with the any-work short-circuit /
// steal-timeout / stealable bitmap). Runs only a few trivial launches.
#include <andes/andes.cuh>
#include <andes/core/work_stealing_executor.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/dims.cuh>
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x + 1); }
};
struct SpawnN {
    int n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(n); }
};

int main() {
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    printf("=== ws_profile_probe (num_sms=%d) ===\n", num_sms);
    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);

    using WS = andes::WorkStealingExecutor<andes::GpuTaskBase*>;
    WS* ws = WS::builder().ring_capacity(1u << 16).intake_capacity(1u << 21).build();
    if (!ws) { printf("build failed\n"); return 1; }

    printf("--- trivial flow: transform->reduce (1 element) x4 ---\n");
    for (int i = 0; i < 4; ++i) {
        auto h = flow(ws).transform(AddOne{}).reduce(andes::sum_reducer<int>())
                     .finalize_with_result().submit(0);
        ws->launch_tasks();   // prints [WS_PROFILE] when built with ANDES_WS_PROFILE
        cudaDeviceSynchronize();
        (void)h.get();
    }

    printf("--- large flow: for_each(1<<20)->transform->reduce x2 ---\n");
    for (int i = 0; i < 2; ++i) {
        auto h = flow(ws).for_each(SpawnN{1 << 20}).transform(AddOne{})
                     .reduce(andes::sum_reducer<int>())
                     .finalize_with_result().submit(0);
        ws->launch_tasks();
        cudaDeviceSynchronize();
        (void)h.get();
    }

    WS::free_on_device(ws);
    printf("=== DONE ===\n");
    return 0;
}
