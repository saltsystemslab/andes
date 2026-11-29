#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/task.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/task_path.cuh>
#include <andes/utils/andes_assert.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/utils/andes_assert.cuh>
#include <andes/core/task_executor.cuh>

using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// Sentinel reducer for fusion-grouping tests below: the fusion algorithm
// only cares that a step is "REDUCE", never invokes its methods. Satisfies
// the .reduce() shape diagnostic (`is_andes_reducer_v` requires get_result).
struct FusionTestReducerStub {
    __device__ int get_result() const { return 0; }
};

static bool flow_allocator_initialized = false;

void init_flow_allocator() {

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

void cleanup_flow_allocator() {
    if (flow_allocator_initialized) {
        printf("Flow: Cleaning up allocator...\n");
        andes_test_free_global_allocator();
        cudaDeviceSynchronize();
        flow_allocator_initialized = false;
        printf("Flow: Allocator cleaned up\n");
    }
}

/**
 * Initialize the andes system
 */
bool andes_init() {
  printf("andes_init called, initializing allocator\n");
  printf("andes_init complete\n");
  return true;
}

/**
 * Close the andes system
 */
void andes_close() {
}





using namespace andes;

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

int test_function_holder_zero_size() {
    using holder_type = function_holder<double_func, operator_type::TRANSFORM, true>;
    
    // Test that function_holder takes zero space
    return (sizeof(holder_type) == 1) ? 1 : 0; // Empty class = 1 byte minimum
}

int test_function_holder_call() {
    using holder_type = function_holder<triple_func, operator_type::TRANSFORM, true>;
    
    // Test that static call works
    auto result = holder_type::call(5);
    return (result == 15) ? 1 : 0;
}

int test_function_holder_constexpr_properties() {
    using holder_type = function_holder<double_func, operator_type::FILTER, true>;
    
    // Test compile-time properties
    constexpr bool is_fusable = holder_type::fusable;
    constexpr auto op = holder_type::operation;
    
    return (is_fusable && op == operator_type::FILTER) ? 1 : 0;
}

int test_flow_basic_creation() {
    auto f = [](int x) { return x * 2; };
    auto g = [](int x) { return x + 1; };
    
    auto flow_chain = flow<void>(nullptr).transform(f).filter(g);
    
    // Test that we can create the flow without errors
    return 1;
}

int test_lambda_holder_apply() {
    auto f = [] __host__ __device__ (int x) { return x * 3; };
    auto holder = lambda_holder<decltype(f), operator_type::TRANSFORM, true>(f);
    
    // Test that lambda_holder can apply its lambda
    auto result = holder.apply(7);
    return (result == 21) ? 1 : 0; // 7 * 3 = 21
}

int test_flow_two_transforms_chain() {
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };  // multiply by 2
    auto f2 = [] __host__ __device__ (int x) { return x + 5; };  // add 5
    
    // Create flow with two transforms
    auto chain = flow<void>{nullptr}.transform(f1).transform(f2).to_chain();
    
    // Test first lambda holder (index 0)
    auto& holder1 = chain.template get<0>();
    auto result1 = holder1.apply(3);  // 3 * 2 = 6
    
    // Test second lambda holder (index 1) 
    auto& holder2 = chain.template get<1>();
    auto result2 = holder2.apply(6);  // 6 + 5 = 11
    
    // Verify both lambdas work correctly
    return (result1 == 6 && result2 == 11) ? 1 : 0;
}

// .no_fuse(): the marked op gets its own group (task) — it neither fuses with
// the op after it nor joins the group before it as a terminator.
int test_fusion_no_fuse_isolates() {
    // [T, T.no_fuse(), T] -> 3 groups of size 1 (without no_fuse: 1 group of 3)
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };
    auto f3 = [] __host__ __device__ (int x) { return x - 1; };
    auto chain = flow<void>{nullptr}.transform(f1).transform(f2).no_fuse().transform(f3).to_chain();
    auto fused = fusion(chain);
    const bool shape = fused.size() == 3 && fused.template get<0>().size() == 1 &&
                       fused.template get<1>().size() == 1 && fused.template get<2>().size() == 1;
    // the wrapped functor still computes the same thing
    auto& marked = chain.template get<1>();
    using H0 = std::decay_t<decltype(chain.template get<0>())>;
    using H1 = std::decay_t<decltype(chain.template get<1>())>;
    const bool same = marked.lambda(6) == 7 && H1::no_fuse && !H0::no_fuse && !H1::fusable;
    return (shape && same) ? 1 : 0;
}

int test_fusion_no_fuse_not_terminator() {
    // [T, T, F.no_fuse(), T, R] -> [T T] [F] [T R]: the marked filter is not
    // absorbed as the first group's terminator; the reduce still terminates its group.
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };
    auto keep = [] __host__ __device__ (int x) { return x % 2 == 0; };
    auto f4 = [] __host__ __device__ (int x) { return x * 3; };
    auto chain = flow<void>{nullptr}.transform(f1).transform(f2).filter(keep).no_fuse()
                     .transform(f4).reduce(FusionTestReducerStub{}).to_chain();
    auto fused = fusion(chain);
    return (fused.size() == 3 && fused.template get<0>().size() == 2 &&
            fused.template get<1>().size() == 1 && fused.template get<2>().size() == 2) ? 1 : 0;
}

int test_fusion_no_fuse_idempotent() {
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };
    auto once  = flow<void>{nullptr}.transform(f1).no_fuse().transform(f2).to_chain();
    auto twice = flow<void>{nullptr}.transform(f1).no_fuse().no_fuse().transform(f2).to_chain();
    using T1 = std::decay_t<decltype(once.template get<0>())>;
    using T2 = std::decay_t<decltype(twice.template get<0>())>;
    return (std::is_same_v<T1, T2> && fusion(once).size() == 2 && fusion(twice).size() == 2) ? 1 : 0;
}

int test_fusion_all_true() {
    // Pattern: [T, T, T] -> Expected: 1 group of size 3
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };
    auto f3 = [] __host__ __device__ (int x) { return x - 1; };
    
    auto chain = flow<void>{nullptr}.transform(f1).transform(f2).transform(f3).to_chain();
    auto fused = fusion(chain);
    
    // Should have 1 group
    constexpr size_t expected_groups = 1;
    size_t actual_groups = fused.size();
    
    // First group should have 3 elements
    auto& group1 = fused.template get<0>();
    size_t group1_size = group1.size();
    
    return (actual_groups == expected_groups && group1_size == 3) ? 1 : 0;
}

int test_fusion_true_and_false() {
    // Pattern: [T, T, R] -> Expected: 1 group of size 3 (reduce ends the group)
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };

    auto chain = flow<void>{nullptr}.transform(f1).transform(f2).reduce(FusionTestReducerStub{}).to_chain();
    auto fused = fusion(chain);
    
    // Debug: print actual results
    printf("DEBUG: fusion groups=%zu, group1_size=%zu\n", fused.size(), fused.template get<0>().size());
    
    // Should have 1 group
    constexpr size_t expected_groups = 1;
    size_t actual_groups = fused.size();
    
    // First group should have 3 elements (T, T, R)
    auto& group1 = fused.template get<0>();
    size_t group1_size = group1.size();
    
    return (actual_groups == expected_groups && group1_size == 3) ? 1 : 0;
}

int test_fusion_all_false() {
    // Pattern: [R, R, R] -> Expected: 3 groups of size 1 each
    auto chain = flow<void>{nullptr}.reduce(FusionTestReducerStub{}).reduce(FusionTestReducerStub{}).reduce(FusionTestReducerStub{}).to_chain();
    const auto fused = fusion(chain);
    
    // Should have 3 groups
    const size_t expected_groups = 3;
    const size_t actual_groups = fused.size();
    
    // Each group should have 1 element
    const auto& group1 = fused.template get<0>();
    const auto& group2 = fused.template get<1>();
    const auto& group3 = fused.template get<2>();
    const size_t group1_size = group1.size();
    const size_t group2_size = group2.size();
    const size_t group3_size = group3.size();
    
    return (actual_groups == expected_groups && 
            group1_size == 1 && group2_size == 1 && group3_size == 1) ? 1 : 0;
}

int test_fusion_break_in_middle() {
    // Pattern: [T, T, R, T, T] -> Expected: 2 groups of sizes 3, 2
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };
    auto f4 = [] __host__ __device__ (int x) { return x * 3; };
    auto f5 = [] __host__ __device__ (int x) { return x + 2; };

    auto chain = flow<void>{nullptr}.transform(f1).transform(f2).reduce(FusionTestReducerStub{}).transform(f4).transform(f5).to_chain();
    auto fused = fusion(chain);
    
    // Should have 2 groups
    const size_t expected_groups = 2;
    const size_t actual_groups = fused.size();
    
    // First group: [T, T, R] = size 3
    auto& group1 = fused.template get<0>();
    const size_t group1_size = group1.size();
    
    // Second group: [T, T] = size 2
    auto& group2 = fused.template get<1>();
    const size_t group2_size = group2.size();
    
    return (actual_groups == expected_groups && 
            group1_size == 3 && group2_size == 2) ? 1 : 0;
}

int test_fusion_variety() {
    // Pattern: [T, R, T, T, R, T] -> Expected: 4 groups of sizes 2, 1, 3, 1
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f3 = [] __host__ __device__ (int x) { return x - 1; };
    auto f4 = [] __host__ __device__ (int x) { return x * 3; };
    auto f6 = [] __host__ __device__ (int x) { return x - 2; };

    auto chain = flow<void>{nullptr}.transform(f1).reduce(FusionTestReducerStub{}).transform(f3).transform(f4).reduce(FusionTestReducerStub{}).transform(f6).to_chain();
    auto fused = fusion(chain);
    
    // Should have 4 groups
    const size_t expected_groups = 3;
    const size_t actual_groups = fused.size();
    
    // Group sizes: [T,R]=2, [T,T,R]=3, [T]=1
    auto& group1 = fused.template get<0>();  // [T, R]
    auto& group2 = fused.template get<1>();  // [T, T, R] 
    auto& group3 = fused.template get<2>();  // [T]
    const size_t group1_size = group1.size();
    const size_t group2_size = group2.size();
    const size_t group3_size = group3.size();
    
    return (actual_groups == expected_groups && 
            group1_size == 2 && group2_size == 3 && group3_size == 1) ? 1 : 0;
}

// Edge Case Tests
int test_fusion_empty_chain() {
    // Pattern: [] -> Expected: 0 groups
    auto chain = flow<void>{nullptr}.to_chain();
    auto fused = fusion(chain);
    
    return (fused.size() == 0) ? 1 : 0;
}

int test_fusion_single_true() {
    // Pattern: [T] -> Expected: 1 group of size 1
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto chain = flow<void>{nullptr}.transform(f1).to_chain();
    auto fused = fusion(chain);
    
    size_t actual_groups = fused.size();
    size_t group1_size = (actual_groups > 0) ? fused.template get<0>().size() : 0;
    
    return (actual_groups == 1 && group1_size == 1) ? 1 : 0;
}

int test_fusion_single_false() {
    // Pattern: [R] -> Expected: 1 group of size 1
    auto chain = flow<void>{nullptr}.reduce(FusionTestReducerStub{}).to_chain();
    auto fused = fusion(chain);
    
    size_t actual_groups = fused.size();
    size_t group1_size = (actual_groups > 0) ? fused.template get<0>().size() : 0;
    
    return (actual_groups == 1 && group1_size == 1) ? 1 : 0;
}

int test_fusion_starts_with_false() {
    // Pattern: [R, T, T] -> Expected: 2 groups of sizes 1, 2
    auto f2 = [] __host__ __device__ (int x) { return x + 1; };
    auto f3 = [] __host__ __device__ (int x) { return x - 1; };

    auto chain = flow<void>{nullptr}.reduce(FusionTestReducerStub{}).transform(f2).transform(f3).to_chain();
    auto fused = fusion(chain);
    
    size_t actual_groups = fused.size();
    size_t group1_size = (actual_groups > 0) ? fused.template get<0>().size() : 0;
    size_t group2_size = (actual_groups > 1) ? fused.template get<1>().size() : 0;
    
    return (actual_groups == 2 && group1_size == 1 && group2_size == 2) ? 1 : 0;
}

int test_fusion_alternating() {
    // Pattern: [T, R, T, R] -> Expected: 2 groups of sizes 2, 2
    auto f1 = [] __host__ __device__ (int x) { return x * 2; };
    auto f3 = [] __host__ __device__ (int x) { return x - 1; };

    auto chain = flow<void>{nullptr}.transform(f1).reduce(FusionTestReducerStub{}).transform(f3).reduce(FusionTestReducerStub{}).to_chain();
    auto fused = fusion(chain);
    
    size_t actual_groups = fused.size();
    size_t group1_size = (actual_groups > 0) ? fused.template get<0>().size() : 0;
    size_t group2_size = (actual_groups > 1) ? fused.template get<1>().size() : 0;
    
    return (actual_groups == 2 && group1_size == 2 && group2_size == 2) ? 1 : 0;
}

int test_lambda_with_context() {
    // Test function that takes templated context
    using HolderType = function_holder<context_multiply<FlowContext<int>>, operator_type::TRANSFORM, true>;
    
    // Create a simple context
    int data[] = {1, 2, 3};
    FlowContext<int> ctx(data, 3, 42);  // thread_id = 42
    
    // Test with context: 5 * 2 + 42 = 52
    auto result = HolderType::call(ctx, 5);

    return (result == 52) ? 1 : 0;

}
    
template<typename Holder>
__global__ void test_lambda_holder_device_kernel(Holder* d_holder, int* result, int input) {
    auto tuple_result = d_holder->apply(input);
    *result = tuple_result.template get<0>();
}

int test_lambda_holder_device_copy() {
    // Create lambda holder on host
    auto f = [] __device__ (int x) { return x * 5; };
    auto h_holder = lambda_holder<decltype(f), operator_type::TRANSFORM, true>(f);
    
    // Allocate device memory
    using holder_type = decltype(h_holder);
    holder_type* d_holder;
    int* d_result;
    
    cudaMalloc(&d_holder, sizeof(holder_type));
    cudaMalloc(&d_result, sizeof(int));
    
    // Copy holder to device
    cudaMemcpy(d_holder, &h_holder, sizeof(holder_type), cudaMemcpyHostToDevice);
    
    // Execute on device
    test_lambda_holder_device_kernel<<<1, 1>>>(d_holder, d_result, 8);
    cudaDeviceSynchronize();
    
    // Copy result back
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_holder);
    cudaFree(d_result);
    
    return (h_result == 40) ? 1 : 0; // 8 * 5 = 40
}

template<typename HolderType>
__global__ void test_minimal_lambda_kernel(HolderType* holder, int* result) {
    int dummy_ctx = 0;
    *result = holder->lambda(dummy_ctx, 42);
}

int test_minimal_lambda_context() {
    // Test the exact pattern we're using in FlowTask
    auto f = [] __device__ (auto& ctx, int x) { return x + 5; };
    auto holder = lambda_holder<decltype(f), operator_type::TRANSFORM, true>(f);
    
    // Copy to device and test like FlowTask does
    using holder_type = decltype(holder);
    holder_type* d_holder;
    int* d_result;
    
    cudaMalloc(&d_holder, sizeof(holder_type));
    cudaMalloc(&d_result, sizeof(int));
    
    cudaMemcpy(d_holder, &holder, sizeof(holder_type), cudaMemcpyHostToDevice);
    
    test_minimal_lambda_kernel<<<1, 1>>>(d_holder, d_result);
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_holder);
    cudaFree(d_result);
    
    return (h_result == 47) ? 1 : 0;
}

template<typename TupleType>
__global__ void test_cudatuple_multiple_holders_kernel(TupleType* d_tuple, int* result, int input) {
    auto& holder1 = d_tuple->template get<0>();
    auto& holder2 = d_tuple->template get<1>();
    auto& holder3 = d_tuple->template get<2>();
    
    int dummy_ctx = 0;
    int result1 = holder1.lambda(dummy_ctx, input);      // x * 2
    int result2 = holder2.lambda(dummy_ctx, result1);    // x + 3  
    int result3 = holder3.lambda(dummy_ctx, result2);    // x - 1
    
    *result = result3;
}

int test_cudatuple_multiple_holders_device_copy() {
    // Create multiple lambda_holders like FlowTaskTransformChain does
    auto f1 = [] __device__ (auto& ctx, int x) { return x * 2; };
    auto f2 = [] __device__ (auto& ctx, int x) { return x + 3; };
    auto f3 = [] __device__ (auto& ctx, int x) { return x - 1; };
    
    auto holder1 = lambda_holder<decltype(f1), operator_type::TRANSFORM, true>(f1);
    auto holder2 = lambda_holder<decltype(f2), operator_type::TRANSFORM, true>(f2);
    auto holder3 = lambda_holder<decltype(f3), operator_type::TRANSFORM, true>(f3);
    
    auto tuple = make_tuple(holder1, holder2, holder3);
    
    using tuple_type = decltype(tuple);
    tuple_type* d_tuple;
    int* d_result;
    
    cudaMalloc(&d_tuple, sizeof(tuple_type));
    cudaMalloc(&d_result, sizeof(int));
    
    // Copy tuple to device
    cudaMemcpy(d_tuple, &tuple, sizeof(tuple_type), cudaMemcpyHostToDevice);
    
    // Execute on device: (4*2+3-1) = 10
    test_cudatuple_multiple_holders_kernel<<<1, 1>>>(d_tuple, d_result, 4);
    cudaDeviceSynchronize();
    
    // Copy result back
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_tuple);
    cudaFree(d_result);
    
    return (h_result == 10) ? 1 : 0; // (4*2+3-1) = 10
}

template<typename HolderChainType>
__global__ void test_holder_chain_kernel(HolderChainType* d_chain, int* result, int input) {
    auto& holder1 = d_chain->holders.template get<0>();
    auto& holder2 = d_chain->holders.template get<1>();
    auto& holder3 = d_chain->holders.template get<2>();
    
    int dummy_ctx = 0;
    int result1 = holder1.lambda(dummy_ctx, input);      // x * 2
    int result2 = holder2.lambda(dummy_ctx, result1);    // x + 3  
    int result3 = holder3.lambda(dummy_ctx, result2);    // x - 1
    
    *result = result3;
}

int test_holder_chain_device_copy() {
    // Create HolderChain like FlowTask does
    auto f1 = [] __device__ (auto& ctx, int x) { return x * 2; };
    auto f2 = [] __device__ (auto& ctx, int x) { return x + 3; };
    auto f3 = [] __device__ (auto& ctx, int x) { return x - 1; };
    
    auto test_flow = flow<void>{nullptr}.transform(f1).transform(f2).transform(f3);
    auto holders = test_flow.to_chain();
    auto holder_chain = HolderChain(holders);
    
    using chain_type = decltype(holder_chain);
    chain_type* d_chain;
    int* d_result;
    
    cudaMalloc(&d_chain, sizeof(chain_type));
    cudaMalloc(&d_result, sizeof(int));
    
    // Copy chain to device
    cudaMemcpy(d_chain, &holder_chain, sizeof(chain_type), cudaMemcpyHostToDevice);
    
    // Execute on device: (4*2+3-1) = 10
    test_holder_chain_kernel<<<1, 1>>>(d_chain, d_result, 4);
    cudaDeviceSynchronize();
    
    // Copy result back
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_chain);
    cudaFree(d_result);
    
    return (h_result == 10) ? 1 : 0; // (4*2+3-1) = 10
}

template<typename ArgPackType>
__global__ void test_argpack_kernel(ArgPackType* d_args, int* result) {
    auto value = d_args->template get<0>();
    *result = value;
}

int test_argpack_device_copy() {
    // Test ArgPack copying like FlowTask does
    auto args = make_arg_pack(42);
    
    using argpack_type = decltype(args);
    argpack_type* d_args;
    int* d_result;
    
    cudaMalloc(&d_args, sizeof(argpack_type));
    cudaMalloc(&d_result, sizeof(int));
    
    // Copy ArgPack to device
    cudaMemcpy(d_args, &args, sizeof(argpack_type), cudaMemcpyHostToDevice);
    
    // Execute on device
    test_argpack_kernel<<<1, 1>>>(d_args, d_result);
    cudaDeviceSynchronize();
    
    // Copy result back
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_args);
    cudaFree(d_result);
    
    return (h_result == 42) ? 1 : 0;
}

template<typename HolderChainType, typename ArgPackType>
struct TestStruct {
    HolderChainType chain;
    ArgPackType args;
    
    __host__ __device__ TestStruct(HolderChainType c, ArgPackType a) : chain(c), args(a) {}
};

template<typename TestStructType>
__global__ void test_combined_kernel(TestStructType* d_struct, int* result) {
    auto& holder1 = d_struct->chain.holders.template get<0>();
    auto input = d_struct->args.template get<0>();
    
    int dummy_ctx = 0;
    *result = holder1.lambda(dummy_ctx, input);
}

int test_combined_holderchain_argpack_copy() {
    // Test combined HolderChain + ArgPack like FlowTask does
    auto f1 = [] __device__ (auto& ctx, int x) { return x * 2; };
    auto f2 = [] __device__ (auto& ctx, int x) { return x + 3; };
    auto f3 = [] __device__ (auto& ctx, int x) { return x - 1; };
    
    auto test_flow = flow<void>{nullptr}.transform(f1).transform(f2).transform(f3);
    auto holders = test_flow.to_chain();
    auto holder_chain = HolderChain(holders);
    auto args = make_arg_pack(5);
    
    TestStruct test_struct(holder_chain, args);
    
    using struct_type = decltype(test_struct);
    struct_type* d_struct;
    int* d_result;
    
    cudaMalloc(&d_struct, sizeof(struct_type));
    cudaMalloc(&d_result, sizeof(int));
    
    // Copy combined structure to device
    cudaMemcpy(d_struct, &test_struct, sizeof(struct_type), cudaMemcpyHostToDevice);
    
    // Execute on device
    test_combined_kernel<<<1, 1>>>(d_struct, d_result);
    cudaDeviceSynchronize();
    
    // Copy result back
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_struct);
    cudaFree(d_result);
    
    return (h_result == 10) ? 1 : 0; // 5 * 2 = 10
}

// FlowTask without GpuTaskBase inheritance for testing
template<typename HolderChainType, typename... Args>
struct SimpleFlowTask {
    HolderChainType holder_chain;
    ArgPack<Args...> args;
    bool filter_passed = true;
    
    __host__ __device__ SimpleFlowTask(HolderChainType h, ArgPack<Args...> a) 
        : holder_chain(h), args(a) {}
    
    __device__ bool run() {
        // Simplified version of FlowTask::run
        int dummy_ctx = 0;
        auto& holder1 = holder_chain.holders.template get<0>();
        auto input = args.template get<0>();
        int result = holder1.lambda(dummy_ctx, input);
        return result > 0;
    }
};

template<typename SimpleFlowTaskType>
__global__ void test_simple_flow_task_kernel(SimpleFlowTaskType* d_task, bool* result) {
    *result = d_task->run();
}

int test_simple_flow_task_device_copy() {
    // Test FlowTask without GpuTaskBase inheritance
    auto f1 = [] __device__ (auto& ctx, int x) { return x * 2; };
    auto f2 = [] __device__ (auto& ctx, int x) { return x + 3; };
    auto f3 = [] __device__ (auto& ctx, int x) { return x - 1; };
    
    auto test_flow = flow<void>{nullptr}.transform(f1).transform(f2).transform(f3);
    auto holders = test_flow.to_chain();
    auto holder_chain = HolderChain(holders);
    auto args = make_arg_pack(5);
    
    SimpleFlowTask simple_task(holder_chain, args);
    
    using task_type = decltype(simple_task);
    task_type* d_task;
    bool* d_result;
    
    cudaMalloc(&d_task, sizeof(task_type));
    cudaMalloc(&d_result, sizeof(bool));
    
    // Copy task to device
    cudaMemcpy(d_task, &simple_task, sizeof(task_type), cudaMemcpyHostToDevice);
    
    // Execute on device
    test_simple_flow_task_kernel<<<1, 1>>>(d_task, d_result);
    cudaDeviceSynchronize();
    
    // Copy result back
    bool h_result;
    cudaMemcpy(&h_result, d_result, sizeof(bool), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_task);
    cudaFree(d_result);
    
    return h_result ? 1 : 0;
}


// Define operations that return raw types (not wrapped)
struct AddFive {
    template<typename Context>
    __device__ int operator()(Context& ctx, int x) const {
        return x + 5;  // Returns raw int, not CudaTuple<int>
    }
};

struct MultiplyThree {
    template<typename Context>
    __device__ int operator()(Context& ctx, int x) const {
        return x * 3;  // Returns raw int
    }
};

struct SubtractTwo {
    template<typename Context>
    __device__ int operator()(Context& ctx, int x) const {
        return x - 2;  // Returns raw int
    }
};

struct StoreResult {
    int* result_ptr;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

// Test auto-wrapping: transforms that return raw types instead of CudaTuple
int test_auto_wrap_chain() {
    init_flow_allocator();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    

    
    // Chain operations without manual wrapping
    auto test_flow = flow(executor)
        .transform(AddFive{})       // 10 + 5 = 15
        .transform(MultiplyThree{})  // 15 * 3 = 45
        .transform(SubtractTwo{})    // 45 - 2 = 43
        .transform(StoreResult{d_result});
    
    auto finalized = test_flow.finalize();
    finalized.submit(10);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("Auto-wrap test: expected 43, got %d\n", h_result);
    return (h_result == 43) ? 1 : 0;
}

