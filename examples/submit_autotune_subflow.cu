// .submit_autotune() on a flow containing .subflow().
//
// Exercises the composite-op regen path: the outer flow has a SUBFLOW
// holder that wraps an inner `flow<...>`. The autotune driver walks the
// holder tree recursively, picks up tunable .block_range<>()'s in BOTH
// the outer and inner flow, and emits per-variant source that rebuilds
// the same nested chain with the chosen blocks baked in.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

struct AddOne {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x + 1);
    }
};
struct MultiplyTwo {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x * 2);
    }
};

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);
    ExecutorT* exec = ExecutorT::generate_on_device(3, 100, 10, 64);

    // Inner flow: AddOne with tunable block range; then MultiplyTwo.
    auto inner = andes::flow(exec)
        .transform(AddOne{}).block_range<1, 8>()
        .transform(MultiplyTwo{});

    // Outer flow: subflow(inner) then a tunable AddOne.
    auto outer = andes::flow(exec)
        .subflow(inner)
        .transform(AddOne{}).block_range<1, 4>()
        .finalize_with_result();

    // 5 → inner: (5+1)*2 = 12 → outer: 12+1 = 13
    const int input    = 5;
    const int expected = 13;

    std::printf("== submit_autotune (subflow) ==\n");
    int winner = outer.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
