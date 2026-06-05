// Autotune across a for_each → subflow → reduce shape.
//
// This used to fail at AOT compile because andes' typed_reduce_kernel
// received a DeviceFuture<int>* from the subflow instead of an int. Fixed
// upstream in andes-core (commit a157eab "fix(reduce): unwrap subflow
// DeviceFuture in typed_reduce_kernel"); this demo confirms autotune also
// works against the shape.
//
// Three tunable leads:
//   .transform(AddOne).block_range<1, 8>()     ← inside subflow
//   .transform(MulTwo).block_range<1, 8>()     ← inside subflow
//   .reduce(SumReducer).block_range<1, 4>()    ← outer
//
// Cartesian: 4 × 4 × 3 = 48 variants. Each spawn produces 10 children,
// each child goes through subflow (5→6→12), reduce sums → expected 120.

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

    andes::init_global_allocator(8ULL << 30, 42, false);
    ExecutorT* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    auto inner = andes::flow(exec)
        .transform(AddOne{}).block_range<1, 8>()
        .transform(MulTwo{}).block_range<1, 8>();

    auto outer = andes::flow(exec)
        .for_each(GenRange{})
        .subflow(inner)
        .reduce(andes::ReducerWrapper<SumReducer>{}).block_range<1, 4>()
        .finalize_with_result();

    const int input    = 5;
    const int expected = 10 * (input + 1) * 2;   // = 120

    std::printf("== submit_autotune (for_each -> subflow -> reduce) ==\n");
    int winner = outer.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  result=%d expected=%d -> %s\n",
                winner, expected, winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
