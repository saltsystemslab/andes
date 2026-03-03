#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <argparse/argparse.hpp>
#include <gpu_error/loads.cuh>

using namespace andes;

using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;


// Baseline reducer - copy of SumReduce from for_each_tests
struct SumReduceBaseline {
    int state;
    uint32_t finalized_flag;
    
    __device__ SumReduceBaseline() : state(0), finalized_flag(0) {}
    
    __device__ static constexpr int default_value() { return 0; }
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {

        int old_val = atomicAdd(&state, value);
        return old_val;
    }
    
    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }
    
    __device__ int get_result() const {
        return state;
    }
};

// Optimized reducer - will use ld_acq semantics to avoid unnecessary reads
struct SumReduceOptimized {
    int state;
    uint32_t finalized_flag;
    
    __device__ SumReduceOptimized() : state(0), finalized_flag(0) {}
    
    __device__ static constexpr int default_value() { return 0; }
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {

        __threadfence();

        if (gpu_error::load_acquire(&finalized_flag) == 1){
            return 1;
        }
        return 0;
    }
    
    __device__ bool try_finalize() {

        if (atomicCAS(&finalized_flag, 0u, 1u) == 0){
            return true;
        }
        return false;
    }
    
    __device__ int get_result() const {
        return state;
    }
};

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int input) const {
        return DIMS<1>(input);  // One billion fanout.
    }
};

struct ResetToOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int input) const {
        return 1;
    }
};

int main(int argc, char** argv) {
    // Test baseline

    printf("Starting program\n");

    argparse::ArgumentParser program("once_reducer_test");

    program.add_argument("--n_threads", "-n").scan<'d', uint32_t>().required();

    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    printf("Argparse parsed?\n");

    auto n_threads = program.get<uint32_t>("--n_threads");


    printf("Starting program with %u threads\n", n_threads);

    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'00, 10'000, 1024);
    
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds;

        
        auto test_flow1 = flow(executor)
            .for_each(GenerateRange{})
            .transform(ResetToOne{})
            .reduce(SumReduceBaseline{});
        
        auto future1 = test_flow1.finalize_with_result().submit(n_threads);
        
        cudaEventRecord(start);
        executor->launch_tasks();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&milliseconds, start, stop);
        
        int result1 = future1.get().template get<0>();
        printf("Baseline result: %d (expected: %u), time: %.3f ms\n", result1, n_threads, milliseconds);
    
    // Test optimized
        
        auto test_flow = flow(executor)
            .for_each(GenerateRange{})
            .transform(ResetToOne{})
            .reduce(SumReduceOptimized{});
        
        auto future = test_flow.finalize_with_result().submit(n_threads);
        
        cudaEventRecord(start);
        executor->launch_tasks();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&milliseconds, start, stop);
        
        int result = future.get().template get<0>();
        printf("Optimized result: %d (expected: %u), time: %.3f ms\n", result, n_threads, milliseconds);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}
