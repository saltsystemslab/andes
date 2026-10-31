#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;

struct Decrement {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x - 1);
    }
};

struct GreaterThanZero {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x > 0;
    }
};

int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_blocks(10)
        .slots_per_block(64));
    
    auto loop_body = flow(rt).transform(Decrement{});
    
    auto main_flow = flow(rt)
        .while_loop(GreaterThanZero{}, loop_body);
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(5);
    rt.launch_tasks();
    
    auto result = handle.get();
    int value = result;
    
    printf("Result: %d (expected 0)\n", value);

    return (value == 0) ? 0 : 1;
}
