// Negative test: .tune_fusion() with no preceding .block_range<>() lead.
// Expected behavior: autotune refuses to sweep and prints a clean error;
// submit_autotune returns the default (0 for int). The program returns 0
// because the failure mode is the SUCCESS path of this test.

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

    // .tune_fusion() first — no preceding lead.
    auto f = andes::flow(exec)
        .for_each(GenRange{})
        .transform(AddOne{}).tune_fusion()          // ← no lead; should error
        .reduce(andes::ReducerWrapper<SumReducer>{})
        .finalize_with_result();

    std::printf("== submit_autotune (no-lead negative test) ==\n");
    std::printf("Expecting: autotune refuses with 'no preceding .block_range<>()'\n\n");

    int winner = f.submit_autotune(5);

    // submit_autotune should have printed an error and returned ResultT{} = 0.
    std::printf("\n== verdict ==\n");
    std::printf("  submit_autotune returned %d (expected 0 because sweep refused)\n",
                winner);
    std::printf("  test passes if you saw a clear error message above.\n");

    ExecutorT::free_on_device(exec);
    return 0;
}
#endif
