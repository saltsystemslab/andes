#include <andes/andes.cuh>
#include <andes/utils/local_vector.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint32_t input) const {
        return DIMS<1>(input);
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t input) const {
        return wrap(ctx.get_task_id());
    }
};

struct GenerateMultiples {
    template<typename Ctx>
    __device__ LocalVector<int> * operator()(Ctx& ctx, int id) const {
        LocalVector<int> * result = ctx.template get_shared_vector<int>(10);
        // Each thread generates id multiples: 0, id, 2*id, 3*id, ...

        auto block = ctx.get_block_team();


        for (int i = 0; i < id; i++) {

            if (block.thread_rank() == 0) result->push_back(i);
            
        }
        return result;
    }
};

struct GetVectorSize {
    template <typename Ctx, typename VectorType>
    __device__ CudaTuple<uint64_t> operator()(Ctx & xtx, VectorType * vec){

        uint64_t size = vec->get_size();

        vec->release();

        return size;

    }
};

int main() {
    printf("Testing LocalVector with aggregate\n");

    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    cudaDeviceSynchronize();

    // Test: 10 threads, each generates id multiples
    // Thread 0: nothing
    // Thread 1: 0
    // Thread 2: 0, 2
    // Thread 3: 0, 3, 6
    // ...
    // Total elements: 0 + 1 + 2 + 3 + ... + 9 = 45
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .aggregate(GenerateMultiples{})
        .transform(GetVectorSize{});
    
    auto future = test_flow.finalize_with_result().submit(10);
    executor->launch_tasks();

    cudaDeviceSynchronize();
    
    auto result = future.get().template get<0>();
    printf("Result vector size: %lu (expected: 45)\n", result);
    
    if (result == 45) {
        printf("SUCCESS: LocalVector aggregate works!\n");
    } else {
        printf("FAILED: Expected 45 elements, got %lu\n", result);
    }
    
    return 0;
}
