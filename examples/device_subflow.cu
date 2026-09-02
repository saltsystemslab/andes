// device_subflow() — construct and launch an entire flow ON THE DEVICE from
// inside a task, returning its result future. The functor builds a flow with
// flow(exec), device_finalize()s it, submits it with a freshly-made future, and
// returns that future; the outer chain continues once it resolves. The functor's
// return type must be spelled explicitly (DeviceFuture<T>*), never `auto`.
//
// Adapted from the device-flow correctness suite (device_finalize / make_future /
// submit_with_future).
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct GenTen { template<class C> __device__ DIMS<1> operator()(C& c, int) const { return DIMS<1>(10); } };
struct TidPlus1 { template<class C> __device__ CudaTuple<int> operator()(C& c, int) const { return wrap((int)c.get_task_id() + 1); } };
struct SumInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

// Builds + submits an inner flow on-device: for_each(10) -> tid+1 -> reduce(sum),
// i.e. sum(1..10) = 55. Returns the inner flow's future.
struct BuildSubflow {
    Exec* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int seed) const {
        auto f = flow(exec)
            .for_each(GenTen{})
            .transform(TidPlus1{})
            .reduce(ReducerWrapper<SumInt>{});
        auto finalized = f.device_finalize();
        auto* future = DeviceFinalizedFlow<decltype(f), Exec>::template make_future<int>();
        finalized.submit_with_future(ctx.round, future, seed);
        return future;
    }
};

struct Double { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x * 2); } };

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 1'000'000, 4'000, 1024);

    auto handle = flow(exec)
        .device_subflow(BuildSubflow{exec})   // inner sum(1..10) = 55
        .transform(Double{})                  // 55 * 2 = 110
        .finalize_with_result()
        .submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    int got = handle.get();
    std::printf("device_subflow: 2 * sum(1..10) = %d (expected 110)\n", got);

    // scoped_runtime owns the executor; no manual free (would double-free).
    return (got == 110) ? 0 : 1;
}
