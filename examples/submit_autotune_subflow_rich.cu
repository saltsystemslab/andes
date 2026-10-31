// Richer .submit_autotune() subflow demo — NESTED subflows.
//
// Shape (3 levels deep):
//   outer ──┬── subflow ──┬── subflow ──┬── transform AddOne  [block_range<1,8>]
//           │             │              └── ...
//           │             └── transform MulTwo                  [block_range<1,8>]
//           └── transform AddOne                                [block_range<1,4>]
//
// Three tunables at three different depths in the tree:
//   @0.0.0  →  innermost AddOne (inside the inner-inner flow)
//   @0.1    →  inner MulTwo (one level up)
//   @1      →  outermost AddOne
//
// Cartesian sweep: 4 × 4 × 3 = 48 variants.
//
// For input N: ((N + 1) * 2) + 1 = N*2 + 3.

#include <andes/andes.cuh>
#include <cstdio>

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

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 2)
        .tasks_per_queue(100)
        .pool_blocks(10)
        .slots_per_block(64));

    auto inner_inner = andes::flow(rt)
        .transform(AddOne{}).block_range<1, 8>();   // innermost tunable

    auto inner = andes::flow(rt)
        .subflow(inner_inner)
        .transform(MulTwo{}).block_range<1, 8>();   // middle tunable

    auto outer = andes::flow(rt)
        .subflow(inner)
        .transform(AddOne{}).block_range<1, 4>()    // outer tunable
        .finalize_with_result();

    const int input    = 5;
    const int expected = (input + 1) * 2 + 1;   // = 13

    std::printf("== submit_autotune (nested subflows) ==\n");
    int winner = outer.submit_autotune(input);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    return winner == expected ? 0 : 1;
}
#endif
