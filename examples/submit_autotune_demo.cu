// `.submit_autotune()` demo — the user-side change to enable autotune is
// exactly one thing: replace `.submit(args).get()` with `.submit_autotune(args)`,
// and add `.block_range<MIN, MAX>()` to whichever ops should be tuned.
// No factory, no template-on-block-size, no macros at the call site.
//
// What CMake (or sbatch, for now) provides via -D:
//   ANDES_AUTOTUNE_USER_SOURCE  — absolute path to THIS .cu file
//   ANDES_AUTOTUNE_INCLUDES     — semicolon-separated -I paths
//   ANDES_AUTOTUNE_ARCH         — e.g. "sm_120"

#include <andes/andes.cuh>
#include <cstdio>

// ─── Functors (must live at namespace scope so the JIT'd .so can name them) ─
struct GenRange {
    template<typename Context>
    __device__ andes::DIMS<1> operator()(Context&, int) const {
        return andes::DIMS<1>(10);
    }
};
struct AddOne {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x + 1);
    }
};
struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

// AOT-only driver — the JIT .so re-includes this file with
// ANDES_AUTOTUNE_VARIANT defined to skip main().
#ifndef ANDES_AUTOTUNE_VARIANT

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 9)
        .tasks_per_queue(1000)
        .pool_blocks(100)
        .slots_per_block(64));

    const int input = 5;
    const int expected = 10 * (input + 1);

    // Plain andes flow, with .block_range<>() declaring the tunable knob.
    // The autotune driver introspects the holder's template args at compile
    // time and sweeps power-of-2 candidates in [1, 16].
    auto f = andes::flow(rt)
        .for_each(GenRange{})
        .transform(AddOne{}).block_range<1, 16>()
        .reduce(andes::ReducerWrapper<SumReducer>{})
        .finalize_with_result();

    std::printf("== submit_autotune (with explicit opts: 2 warmup + 5 timed) ==\n");
    int winner = f.submit_autotune(
        andes::AutotuneOpts{.warmup = 2, .timed = 5},
        input);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    return winner == expected ? 0 : 1;
}

#endif  // !ANDES_AUTOTUNE_VARIANT
