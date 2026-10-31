#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_capacity(640));

    auto my_flow = flow(rt)
        .transform(AddOne{})
        .transform(MultiplyTwo{});

    auto finalized = my_flow.finalize_with_result();
    auto handle    = finalized.submit(42);
    rt.launch_tasks();

    int result = handle.get();

    printf("Result: %d (expected 86)\n", result);

    return (result == 86) ? 0 : 1;
}
