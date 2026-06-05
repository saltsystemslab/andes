// Linear-mode .submit_autotune() demo.
//
// Three leads (one per .block_range), one .tune_fusion() rider:
//
//   .transform(AddOne).block_range<1, 16>()    ← lead @1, cand={1,2,4,8,16}
//   .transform(MulTwo).block_range<1, 8>()      ← lead @2, cand={1,2,4,8}
//   .transform(AddTwo).tune_fusion()            ← tied to lead @2
//   .reduce(SumReducer).block_range<1, 4>()    ← lead @4, cand={1,2,4}
//
// Full Cartesian: 5 × 4 × 3 = 60 probe variants + 0 final = 60.
// Linear        : 5 + 4 + 3 + 1 = 13 variants (5 + 4 + 3 truncated probes,
//                 + 1 full-flow final).
//
// Each linear probe is truncated immediately after the lead being measured,
// so the per-probe kernel is shorter (less downstream work).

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
        .transform(MulTwo{}).block_range<1, 8>()
        .transform(AddTwo{}).tune_fusion()
        .reduce(andes::ReducerWrapper<SumReducer>{}).block_range<1, 4>()
        .finalize_with_result();

    const int input    = 5;
    const int expected = 10 * (((input + 1) * 2) + 2);  // = 140

    std::printf("== submit_autotune_linear ==\n");
    int winner = f.submit_autotune_linear(input);

    std::printf("\n== verdict ==\n");
    std::printf("  result=%d expected=%d -> %s\n",
                winner, expected, winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
