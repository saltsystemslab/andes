#include <andes/core/flow.cuh>
#include <andes/utils/andes_assert.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/utils/dummy_context.cuh>

using namespace andes;

static bool flow_allocator_initialized = false;

void init_flow_allocator_2() {
    
    if (flow_allocator_initialized) return;
    
    printf("Flow: Initializing allocator...\n");
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Flow: ERROR during allocator init: %s\n", cudaGetErrorString(err));
        return;
    }
    
    // Extra sync to ensure allocator is ready
    cudaDeviceSynchronize();
    
    flow_allocator_initialized = true;
    printf("Flow: Allocator initialized\n");
}


// Template function for context-aware operation (CUDA compatible)
template<typename ContextType>
__host__ __device__ int context_multiply(ContextType& ctx, int x) {
    return x * 2 + ctx.thread_id;
}

// Simple transform function for evaluator test
template<typename ContextType>
__host__ __device__ int simple_transform(ContextType& ctx, int x) {
    return x * 3;
}

// Second transform function for chaining test
template<typename ContextType>
__host__ __device__ int add_transform(ContextType& ctx, int x) {
    return x + 10;
}

template <typename ContextType>
__host__ __device__ bool greater_than_10(ContextType& ctx, int x){
    return x > 10;
}

// Additional transform functions for task chain tests
template<typename ContextType>
__host__ __device__ int multiply_by_3(ContextType& ctx, int x) {
    return x * 3;
}

template<typename ContextType>
__host__ __device__ int multiply_by_2(ContextType& ctx, int x) {
    return x * 2;
}

template<typename ContextType>
__host__ __device__ int add_10(ContextType& ctx, int x) {
    return x + 10;
}

template<typename ContextType>
__host__ __device__ int identity(ContextType& ctx, int x) {
    return x;
}

// Namespace-scope functions for template parameters (CUDA-compatible)
__host__ __device__ constexpr int double_func(int x) { return x * 2; }
__host__ __device__ constexpr int triple_func(int x) { return x * 3; }


template<typename TupleType>
__global__ void test_cudatuple_holders_kernel(TupleType* d_tuple, int* result, int input) {
    auto& holder = d_tuple->template get<0>();
    DummyContext dummy_ctx;
    *result = holder.lambda(dummy_ctx, input);
}

int test_cudatuple_holders_device_copy() {
    // Create a CudaTuple of lambda_holders like FlowTask does
    auto f = [] __device__ (auto& ctx, int x) { return x * 7; };
    auto holder = lambda_holder<decltype(f), operator_type::TRANSFORM, true>(f);
    auto tuple = make_tuple(holder);
    
    using tuple_type = decltype(tuple);
    tuple_type* d_tuple;
    int* d_result;
    
    cudaMalloc(&d_tuple, sizeof(tuple_type));
    cudaMalloc(&d_result, sizeof(int));
    
    // Copy tuple to device
    cudaMemcpy(d_tuple, &tuple, sizeof(tuple_type), cudaMemcpyHostToDevice);
    
    // Execute on device
    test_cudatuple_holders_kernel<<<1, 1>>>(d_tuple, d_result, 6);
    cudaDeviceSynchronize();
    
    // Copy result back
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_tuple);
    cudaFree(d_result);
    
    return (h_result == 42) ? 1 : 0; // 6 * 7 = 42
}

int test_evaluator_single_transform() {
    // Create flow with single transform using template function
    auto chain = flow<void>{nullptr}.transform(simple_transform<FlowContext<int>>).to_chain();
    
    // Create evaluator
    auto eval = make_evaluator(chain);
    
    // Create context
    int data[] = {1, 2, 3};
    FlowContext<int> ctx(data, 3, 0);
    
    // Execute: 7 * 3 = 21
    auto result = eval.execute(ctx, 7);
    
    return (result == make_tuple(21)) ? 1 : 0;
}

int test_evaluator_two_transforms() {
    // Create flow with two transforms: multiply by 3, then add 10
    auto chain = flow<void>{nullptr}.transform(simple_transform<FlowContext<int>>)
                         .transform(add_transform<FlowContext<int>>)
                         .to_chain();
    
    // Create evaluator
    auto eval = make_evaluator(chain);
    
    // Create context
    int data[] = {1, 2, 3};
    FlowContext<int> ctx(data, 3, 0);
    
    // Execute: (5 * 3) + 10 = 15 + 10 = 25
    auto result = eval.execute(ctx, 5);
    
    return (result == make_tuple(25)) ? 1 : 0;
}

int test_evaluator_filter_pass() {
    // Create flow with filter that should pass
    auto chain = flow<void>{nullptr}.filter(greater_than_10<FlowContext<int>>)
                         .to_chain();
    
    // Create evaluator
    auto eval = make_evaluator(chain);
    
    // Create context
    int data[] = {1, 2, 3};
    FlowContext<int> ctx(data, 3, 0);
    
    auto result = eval.execute(ctx, 11);
    
    return (result == make_tuple(11)) && (eval.execution_succeeded());
}

int test_evaluator_filter_fail() {
    // Create flow with filter that should fail
    auto chain = flow<void>{nullptr}.filter(greater_than_10<FlowContext<int>>)
                         .to_chain();
    
    // Create evaluator
    auto eval = make_evaluator(chain);
    
    // Create context
    int data[] = {1, 2, 3};
    FlowContext<int> ctx(data, 3, 0);
    
    auto result = eval.execute(ctx, 9);
    
    return (!eval.execution_succeeded());
}
