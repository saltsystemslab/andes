#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <cstdint>

using namespace andes;


struct FanOut10 {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint32_t input) const {
        return DIMS<1>(10);  // 1D with 10 elements
    }
};

struct AccumulateId {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint32_t input) const {
        return wrap(input*10+ctx.get_task_id());
    }
};

struct PrintId {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint32_t input) const {
        printf("My ID is %lu\n", input);

        return wrap(input);
    }
};

struct SkyNetReduce {
    uint64_t state;
    uint32_t finalized_flag;
    
    __device__ SkyNetReduce() : state(0), finalized_flag(0) {}
    
    __device__ static constexpr uint64_t default_value() { return 0ULL; }
    
    template<typename Context>
    __device__ uint64_t operator()(Context& ctx, uint32_t value) {
        uint64_t old_val = atomicAdd((unsigned long long int *)&state, (unsigned long long int)value);
        __threadfence();  // Ensure atomicAdd is visible before try_finalize
        return old_val;
    }
    
    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }
    
    __device__ uint64_t get_result() const {
        return state;
    }
};

void run_skynet(int iteration, FILE* csv_file = nullptr) {
    printf("\nSolving Skynet Problem... Iter %d\n", iteration);
    
    // Initialize allocator
    andes::init_global_allocator(50ULL * 1024 * 1024 * 1024, 42);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Create executor with memory pool
    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 4'000'000'000ULL;
    const uint64_t blocks_in_pool = 2'000'000ULL;
    const uint64_t slots_per_block = 1024;
    
    ExecutorType* executor = ExecutorType::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return;
    }



    auto skynet_flow = flow(executor)
    .for_each(FanOut10{}) //10
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 100
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 1,000
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 10,000
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 100,000
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 1,000,000
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 10,000,000
    .transform(AccumulateId{})
    .for_each(FanOut10{}) // 100,000,000
    .transform(AccumulateId{})
    .reduce(SkyNetReduce{});

    auto finalized_skynet = skynet_flow.finalize_with_result();

    auto handle = finalized_skynet.submit(0U);
    
    // // Create and finalize flow
    // auto queens_flow = create_n_queens_flow<N>(executor);
    // auto finalized_queens = queens_flow.finalize_with_result();
    
    // // Submit initial solution
    // n_queens_solution<N> initial_solution;

    cudaDeviceSynchronize();
    
    // Start timing
    cudaEventRecord(start);
    
    // auto handle = finalized_queens.submit(initial_solution, 0);
    
    // Launch executor
    executor->launch_tasks();
    
    // Stop timing
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    auto result_opt = handle.try_get();
    uint64_t solution_count = 0;
    if (result_opt.has_value()) {
        solution_count = result_opt->template get<0>();
    }
    
    printf("Summed %lu final count for 100M skynet problem in %.3f ms\n", solution_count, milliseconds);
    
    // Write to CSV if file provided
    if (csv_file != nullptr) {
        fprintf(csv_file, "%d,%lu,%.3f\n", iteration, solution_count, milliseconds);
        fflush(csv_file);
    }
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
}

int main() {
    printf("Skynet problem using the Andes flow system\n");
    
    // Open CSV file
    FILE* csv_file = fopen("skynet_results.csv", "w");
    if (csv_file != nullptr) {
        fprintf(csv_file, "Iteration, Solution_count, Time_ms\n");
    }

    for (int i = 0; i < 10; i++){
        run_skynet(i,csv_file);
    }
    
    
    // Close CSV file
    if (csv_file != nullptr) {
        fclose(csv_file);
        printf("\nResults written to skynet_results.csv\n");
    }
    
    return 0;
}
