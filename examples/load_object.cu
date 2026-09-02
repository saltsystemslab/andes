// load() — device-thread-driven host->device load producing a result future.
//
// andes::load_object(exec, ptr) pulls a value from device-accessible host memory
// (managed / pinned+mapped) into device memory using an Andes task, and hands
// back a future. A downstream flow takes that future as a submit() argument;
// Andes defers it on-device until the load resolves, then runs it with the
// unwrapped value — no host round-trip. (load_* lives in
// <andes/operations/load.cuh>, pulled in by <andes/andes.cuh>.)
//
// Based on the load correctness suite.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct UseLoaded {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x + 1); }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::builder().build();   // default max_threads_per_task = 2^31

    int* src = nullptr;
    cudaMallocManaged(&src, sizeof(int));
    *src = 4242;

    auto loaded = andes::load_object(exec, src);        // SubmissionHandle<int>
    auto out = flow(exec)
        .transform(UseLoaded{})                          // sees the loaded value
        .finalize_with_result()
        .submit(loaded);                                 // defers on the load future
    exec->launch_tasks();
    cudaDeviceSynchronize();

    int got = out.get();
    std::printf("load_object: transform(loaded 4242) = %d (expected 4243)\n", got);

    cudaFree(src);
    // scoped_runtime owns the executor; no manual free (would double-free).
    return (got == 4243) ? 0 : 1;
}
