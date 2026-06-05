// .tune_fusion() demo — pin block to a predecessor's tunable lead.
//
// Shape:
//   .transform(AddOne).block_range<1, 16>()    ← lead, swept over {1,2,4,8,16}
//   .transform(MulTwo).tune_fusion()           ← TIED to AddOne's chosen block
//   .reduce(SumReducer).block_range<1, 4>()    ← independent lead, swept {1,2,4}
//
// Sweep is 5 × 3 = 15 variants (the tied transform is NOT a separate axis —
// it rides on AddOne's block). Without .tune_fusion(), an independent sweep
// would be 5 × 5 × 3 = 75 variants, many of which break fusion.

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
struct MulTwo {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x * 2);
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

    auto f = andes::flow(exec)
        .for_each(GenRange{})
        .transform(AddOne{}).block_range<1, 16>()   // lead
        .transform(MulTwo{}).tune_fusion()           // tied to AddOne
        .reduce(andes::ReducerWrapper<SumReducer>{}).block_range<1, 4>()
        .finalize_with_result();

    const int input    = 5;
    const int expected = 10 * (input + 1) * 2;       // = 120

    std::printf("== submit_autotune (.tune_fusion) ==\n");
    int winner = f.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
