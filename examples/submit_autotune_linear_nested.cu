// Linear mode against a flow with a tunable INSIDE a subflow.
// Exercises emit_chain's recursive truncation — the per-lead probe must
// truncate inside the sub-flow, not at the root.
//
// Shape:
//   .subflow(
//       andes::flow(rt)
//         .transform(AddOne).block_range<1, 16>()   ← lead @0.0 (nested)
//         .transform(Square)
//   )
//   .transform(AddOne).block_range<1, 4>()           ← lead @1 (root)
//
// Two leads, paths @0.0 and @1.

#include <andes/andes.cuh>
#include <cstdio>

struct AddOne {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 1); }
};
struct Square {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x * x); }
};

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 2)
        .tasks_per_queue(100)
        .pool_blocks(10)
        .slots_per_block(64));

    auto inner = andes::flow(rt)
        .transform(AddOne{}).block_range<1, 16>()
        .transform(Square{});

    auto outer = andes::flow(rt)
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

    return winner == expected ? 0 : 1;
}
#endif
