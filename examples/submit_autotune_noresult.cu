// .submit_autotune() on FinalizedFlow (fire-and-forget — no result).
//
// Verifies T2: same UX as the result-returning variant, just .finalize()
// instead of .finalize_with_result() and the method returns void.

#include <andes/andes.cuh>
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

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 9)
        .tasks_per_queue(1000)
        .pool_blocks(100)
        .slots_per_block(64));

    // FinalizedFlow (no result) — terminal is transform, fire-and-forget.
    auto f = andes::flow(rt)
        .for_each(GenRange{})
        .transform(AddOne{}).block_range<1, 8>()
        .finalize();

    std::printf("== submit_autotune (no result) ==\n");
    f.submit_autotune(5);

    std::printf("\ndone.\n");
    return 0;
}
#endif
