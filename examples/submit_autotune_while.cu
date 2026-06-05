// .submit_autotune() on a flow with .while_loop(condition, body).
//
// while_loop emits two paired holders into the outer flow: a
// WHILE_CONDITION (holding the condition functor) and a WHILE_BODY
// (holding the inner flow). The regen must detect the pair and emit a
// single `.while_loop(C{}, andes::flow(exec)<inner>)` call.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

struct Decrement {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x - 1);
    }
};
struct GreaterThanZero {
    template<typename Context>
    __device__ bool operator()(Context&, int x) const { return x > 0; }
};

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);
    ExecutorT* exec = ExecutorT::generate_on_device(3, 100, 10, 64);

    // Loop body has the tunable knob.
    auto body = andes::flow(exec)
        .transform(Decrement{}).block_range<1, 4>();

    auto outer = andes::flow(exec)
        .while_loop(GreaterThanZero{}, body)
        .finalize_with_result();

    const int input    = 5;
    const int expected = 0;  // 5 → 4 → 3 → 2 → 1 → 0, then condition false

    std::printf("== submit_autotune (while_loop) ==\n");
    int winner = outer.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
