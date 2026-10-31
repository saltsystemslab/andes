#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;

struct SplitValue {
    template<typename Context>
    __device__ CudaTuple<int, int> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2);
    }
};

struct AddPair {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b) const {
        return wrap(a + b);
    }
};

int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_blocks(10)
        .slots_per_block(64));
    
    auto flow1 = flow(rt)
        .transform(SplitValue{})
        .transform(AddPair{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(5);
    rt.launch_tasks();
    
    auto result = handle.get();
    int value = result;
    
    printf("Result: %d (expected 15)\n", value);

    return (value == 15) ? 0 : 1;
}
