// Chain of two .tune_fusion() ties after one .block_range<>() lead.
//
//   .transform(AddOne).block_range<1, 16>()    ← lead, swept {1,2,4,8,16}
//   .transform(MulTwo).tune_fusion()            ← tied to AddOne
//   .transform(AddTwo).tune_fusion()            ← also tied to AddOne (not MulTwo)
//   .reduce(...).block_range<1, 4>()            ← independent lead
//
// Sweep size: 5 × 3 = 15 (two ties contribute zero axes).
// For each variant, all three transforms share the lead's chosen block,
// so they stay fused. Per child: ((5+1)*2)+2 = 14.  Sum over 10 = 140.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

struct GenRange {
    template<typename C>
    __device__ andes::DIMS<1> operator()(C&, int) const { return andes::DIMS<1>(10); }
};
struct AddOne {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 1); }
};
struct MulTwo {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x * 2); }
};
struct AddTwo {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 2); }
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

    andes::init_global_allocator(8ULL << 30, 42, false);
    auto* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    auto f = andes::flow(exec)
        .for_each(GenRange{})
        .transform(AddOne{}).block_range<1, 16>()
        .transform(MulTwo{}).tune_fusion()
        .transform(AddTwo{}).tune_fusion()
        .reduce(andes::ReducerWrapper<SumReducer>{}).block_range<1, 4>()
        .finalize_with_result();

    const int input    = 5;
    const int expected = 10 * (((input + 1) * 2) + 2);  // = 140

    std::printf("== submit_autotune (chain of two ties) ==\n");
    int winner = f.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  result=%d expected=%d -> %s\n",
                winner, expected, winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
