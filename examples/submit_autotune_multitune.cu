// Multi-tunable .submit_autotune() demo.
//
// Two ops carry .block_range<>(): the transform AND the reduce. The driver
// auto-discovers both, takes the Cartesian product of their candidate sets,
// and reports the winning combination.

#include <andes/andes.cuh>
#include <cstdio>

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

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 9)
        .tasks_per_queue(1000)
        .pool_blocks(100)
        .slots_per_block(64));

    const int input    = 5;
    const int expected = 10 * (input + 1);

    // Two .block_range<>() declarations → two tunable axes → Cartesian sweep.
    auto f = andes::flow(rt)
        .for_each(GenRange{})
        .transform(AddOne{}).block_range<1, 8>()
        .reduce(andes::ReducerWrapper<SumReducer>{}).block_range<1, 4>()
        .finalize_with_result();

    std::printf("== submit_autotune (multi-tunable) ==\n");
    int winner = f.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    return winner == expected ? 0 : 1;
}
#endif
