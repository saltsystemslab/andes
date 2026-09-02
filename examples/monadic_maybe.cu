// Monadic operators: wrap_in<M>() / unwrap_present() / unwrap_or().
//
// `wrap_in<Maybe>()` enters an optional-typed chain (value -> Maybe<value>);
// subsequent transforms are then implicitly lifted over it. A "bind-style"
// transform can return a Maybe directly to introduce an empty. `unwrap_or(d)`
// exits, replacing empties with `d`; `unwrap_present()` exits by dropping empties.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

__device__ int g_result = 0;

// Bind-style transform (returns Maybe): keep odd values, drop (empty) even ones.
struct KeepOdd {
    template<typename Ctx>
    __device__ Maybe<int> operator()(Ctx& ctx, int x) const {
        if ((x & 1) == 0) return Maybe<int>{};   // empty
        return Maybe<int>{x};                    // present
    }
};

struct Report {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        g_result = x;
        return wrap(x);
    }
};

// unwrap_or(): empties become the default, element count preserved.
static int run_or(Exec* exec, int input) {
    auto handle = flow(exec)
        .wrap_in<Maybe>()          // enter Maybe: int -> Maybe<int>
        .transform(KeepOdd{})      // bind: even -> empty, odd -> present
        .unwrap_or(-1)             // exit: empty -> -1
        .transform(Report{})
        .finalize_with_result()
        .submit(input);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    int r = 0;
    cudaMemcpyFromSymbol(&r, g_result, sizeof(r));
    (void)handle;
    return r;
}

// unwrap_present(): empties are DROPPED entirely — no downstream task runs for
// them, so g_result keeps its sentinel when the value was filtered out.
static int run_present(Exec* exec, int input, int sentinel) {
    cudaMemcpyToSymbol(g_result, &sentinel, sizeof(sentinel));
    flow(exec)
        .wrap_in<Maybe>()
        .transform(KeepOdd{})
        .unwrap_present()          // exit: empty -> dropped (no continuation)
        .transform(Report{})
        .finalize()
        .submit(input);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    int r = 0;
    cudaMemcpyFromSymbol(&r, g_result, sizeof(r));
    return r;
}

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(20, 1 << 15, 2048, 256);

    int odd  = run_or(exec, 7);   // 7 is odd  -> kept  -> 7
    int even = run_or(exec, 4);   // 4 is even -> empty -> unwrap_or(-1) -> -1
    std::printf("unwrap_or: odd(7)=%d (expected 7), even(4)=%d (expected -1)\n", odd, even);

    int kept    = run_present(exec, 7, /*sentinel=*/-999);  // odd  -> present -> 7
    int dropped = run_present(exec, 4, /*sentinel=*/-999);  // even -> dropped -> sentinel stays
    std::printf("unwrap_present: kept(7)=%d (expected 7), dropped(4)=%d (expected -999)\n",
                kept, dropped);

    // scoped_runtime owns the executor; no manual free (would double-free).
    return (odd == 7 && even == -1 && kept == 7 && dropped == -999) ? 0 : 1;
}
