// Multi-tunable .submit_autotune() demo.
//
// Two ops carry .block_range<>(): the transform AND the reduce. The driver
// auto-discovers both, takes the Cartesian product of their candidate sets,
// and reports the winning combination.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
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

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);
    ExecutorT* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    const int input    = 5;
    const int expected = 10 * (input + 1);

    // Two .block_range<>() declarations → two tunable axes → Cartesian sweep.
    auto f = andes::flow(exec)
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

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
