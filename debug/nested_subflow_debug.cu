#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/testing/testContext.cuh>
#include <stdio.h>

using namespace andes;

using TestExecutor = Executor<GpuTaskBase*, TestContext>;

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int start) const {
        return DIMS<1>(10);  // Back to 10 items
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        return wrap(ctx.get_task_id());
    }
};

struct SumReducer {
    int sum = 0;
    int finalized = 0;
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&sum, value);
    }
    
    __device__ int get_result() const {
        return sum;
    }
    
    __device__ static constexpr int default_value() { return 0; }
    
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

struct PassThrough {
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

struct vecFanOut {
    template<typename Ctx, typename VectorType>
    __device__ DIMS<1> operator()(Ctx& ctx, VectorType* vec) const {
        return DIMS<1>(vec->get_size());
    }
};

struct ReadVector {
    template<typename Ctx, typename VectorType>
    __device__ CudaTuple<int> operator()(Ctx& ctx, VectorType* vector) const {
        uint64_t tid = ctx.get_task_id();
        return wrap((*vector)[tid].template get<0>());
    }
};

int main() {
    cudaDeviceReset();
    
    const uint32_t n_queues = 15;
    const uint32_t tasks_per_queue = 10000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    // Innermost: for_each → reduce
    auto innermost = flow(executor)
        .for_each(GenerateRange{})  
        .reduce(SumReducer{});

    // Middle: for_each → transform → subflow(innermost) → aggregate
    auto middle = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(innermost)
        .aggregate(PassThrough{});
    
    // Main: for_each → subflow(middle) → for_each(vecFanOut) → transform(ReadVector) → reduce
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(middle)
        .for_each(vecFanOut{})
        .transform(ReadVector{})
        .reduce(SumReducer{});

    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(1);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result.template get<0>();

    printf("Result: %d\n", value);
    
    TestExecutor::free_on_device(executor);
    
    return 0;
}
