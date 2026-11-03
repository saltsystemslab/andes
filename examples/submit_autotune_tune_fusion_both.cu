// Negative test: .block_range<>() AND .tune_fusion() on the same op.
// Expected behavior: static_assert fires at compile time with the
// "ERROR: Cannot combine .block_range<>() and .tune_fusion()" message.
//
// This file is gated behind ANDES_BUILD_TUNE_FUSION_NEGATIVE so a normal
// build still succeeds. Run the dedicated sbatch to exercise the failure.

#include <andes/andes.cuh>
#include <cstdio>

struct AddOne {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 1); }
};

int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 9)
        .tasks_per_queue(1000)
        .pool_blocks(100)
        .slots_per_block(64));

    // Both modifiers on the same op — should NOT compile.
    auto f = andes::flow(rt)
        .transform(AddOne{}).block_range<1, 16>().tune_fusion()
        .finalize_with_result();

    (void)f;
    std::printf("BUG: this line should be unreachable — static_assert should have fired\n");
    return 1;
}
