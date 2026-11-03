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

struct PassThrough {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

struct GetVectorSize {
    template<typename Context, typename Vector>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        return wrap(vec->size());
    }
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
        .aggregate(PassThrough{})
        .transform(GetVectorSize{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(10);
    rt.launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint64_t size = result;
    
    printf("Collected %lu values (expected 10)\n", size);

    return (size == 10) ? 0 : 1;
}
