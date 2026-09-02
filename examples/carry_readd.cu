// carry() / readd() — stash arguments across intermediate stages.
//
// `carry(F)` runs F on the current args; F returns `wrap(carried, passthrough)`.
// The carried tuple is stashed and the passthrough continues down the chain, so
// intermediate ops see a narrower argument list. `readd()` restores the stashed
// args, re-appending them to the current ones.
//
// Here we stash (b, c), transform only `a`, then readd (b, c). Based on the
// carry_readd correctness suite.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct SplitArgs {
    template<typename Ctx, typename T1, typename T2, typename T3>
    __device__ CudaTuple<CudaTuple<T2, T3>, CudaTuple<T1>>
    operator()(Ctx& ctx, T1 a, T2 b, T3 c) const {
        return wrap(wrap(b, c), wrap(a));   // wrap(carried=(b,c), passthrough=(a))
    }
};

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int a) const { return wrap(a + 1); }
};

struct Verify {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int a, int b, int c) const {
        return wrap((a == 11 && b == 20 && c == 30) ? 1 : 0);
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(10, 100, 10, 64);

    auto handle = flow(exec)
        .carry(SplitArgs{})       // stash (b, c); pass through (a)
        .transform(AddOne{})      // sees only `a` -> a + 1
        .readd()                  // restore (b, c): args become (a+1, b, c)
        .transform(Verify{})
        .finalize_with_result()
        .submit(10, 20, 30);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    int ok = handle.get();
    std::printf("carry/readd: verify = %d (expected 1)\n", ok);
    // scoped_runtime owns the executor; no manual free (would double-free).
    return ok ? 0 : 1;
}
