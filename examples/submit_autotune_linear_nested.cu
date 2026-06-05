// Linear mode against a flow with a tunable INSIDE a subflow.
// Exercises emit_chain's recursive truncation — the per-lead probe must
// truncate inside the sub-flow, not at the root.
//
// Shape:
//   .subflow(
//       andes::flow(exec)
//         .transform(AddOne).block_range<1, 16>()   ← lead @0.0 (nested)
//         .transform(Square)
//   )
//   .transform(AddOne).block_range<1, 4>()           ← lead @1 (root)
//
// Two leads, paths @0.0 and @1.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

struct AddOne {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 1); }
};
struct Square {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x * x); }
};

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::init_global_allocator(8ULL << 30, 42, false);
    auto* exec = ExecutorT::generate_on_device(3, 100, 10, 64);

    auto inner = andes::flow(exec)
        .transform(AddOne{}).block_range<1, 16>()
        .transform(Square{});

    auto outer = andes::flow(exec)
        .subflow(inner)
        .transform(AddOne{}).block_range<1, 4>()
        .finalize_with_result();

    const int input    = 5;
    const int expected = (input + 1) * (input + 1) + 1;   // = 37

    std::printf("== submit_autotune_linear (nested tunable) ==\n");
    int winner = outer.submit_autotune_linear(input);

    std::printf("\n== verdict ==\n");
    std::printf("  result=%d expected=%d -> %s\n",
                winner, expected, winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
