// Negative test: .block_range<>() AND .tune_fusion() on the same op.
// Expected behavior: static_assert fires at compile time with the
// "ERROR: Cannot combine .block_range<>() and .tune_fusion()" message.
//
// This file is gated behind ANDES_BUILD_TUNE_FUSION_NEGATIVE so a normal
// build still succeeds. Run the dedicated sbatch to exercise the failure.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

struct AddOne {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 1); }
};

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

int main() {
    andes::init_global_allocator(8ULL << 30, 42, false);
    auto* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    // Both modifiers on the same op — should NOT compile.
    auto f = andes::flow(exec)
        .transform(AddOne{}).block_range<1, 16>().tune_fusion()
        .finalize_with_result();

    (void)f;
    std::printf("BUG: this line should be unreachable — static_assert should have fired\n");
    return 1;
}
