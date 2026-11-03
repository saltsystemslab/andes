#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;

struct GenerateRange {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int n) const {
        return DIMS<1>(10);
    }
};

struct GetIndex {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int start) const {
        auto coords = ctx.get_coords();
        return wrap(start + coords[0]);
    }
};

struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(512)
        .tasks_per_queue(1000)
        .pool_blocks(100)
        .slots_per_block(64));
    
    auto flow1 = flow(rt)
        .for_each(GenerateRange{})
        .transform(GetIndex{})
        .reduce(ReducerWrapper<SumReducer>{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(10);
    rt.launch_tasks();
    
    auto result = handle.get();
    int value = result;
    
    printf("Sum: %d (expected 145)\n", value);

    return (value == 145) ? 0 : 1;
}
