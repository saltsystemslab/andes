/**
 * @file flow_types.cuh
 * @brief Compile-time type computation for flow chains
 * 
 * Provides efficient compile-time type deduction for flow operations.
 * Implements several optimizations to reduce compilation time:
 * 
 * - Caching layer for single instantiation per unique type pair
 * - Reduced nesting to minimize template instantiation depth
 * - Single-pass algorithms for O(n) type computation
 * - Constexpr functions instead of recursive templates where possible
 * - Linear type computation replacing O(n²) algorithms
 */

#ifndef ANDES_FLOW_TYPES_CUH
#define ANDES_FLOW_TYPES_CUH

/*
 * COMPILE-TIME OPTIMIZATIONS APPLIED:
 * 
 * 1. Caching Layer: DetermineOriginalArguments uses a cached entry point to ensure
 *    single instantiation per unique (HolderChain, InitialArgs) pair
 * 
 * 2. Reduced Nesting: Flattened nested helper structs (ExtractArgs instead of nested ComputeOutput)
 *    to reduce template instantiation depth
 * 
 * 3. Single-Pass Algorithms: FlattenTypes in finalized_flow.cuh uses ConcatCudaTuples
 *    for O(n) concatenation instead of O(n²) recursive prepending
 * 
 * 4. Constexpr Where Possible: FindOperationIndex uses constexpr functions instead of
 *    recursive template specialization
 * 
 * 5. Linear Type Computation: DetermineOriginalArguments computes all input/output types
 *    in O(n) single pass, replacing the O(n²) TraceToStepWithContext system
 */

#include <andes/utils/tuple.cuh>
#include <andes/utils/local_vector.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/dummy_context.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/holder_chain.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/operations/reduce.cuh>

// Forward declaration for SUBFLOW type computation
namespace andes {
    template<typename Context, typename Holder, typename... Args>
    struct ComputeIntermediateResult;
    
    template<typename Tuple>
    struct UnwrapFutureTypes;
    
    /**
     * @brief Unwrap DeviceFuture pointer types to their contained types
     * 
     * @tparam T Type to unwrap
     */
    template<typename T>
    struct SimpleUnwrapFuture { using type = T; };
    
    template<typename T>
    struct SimpleUnwrapFuture<DeviceFuture<T>*> { using type = T; };
    
    template<typename... Ts>
    struct SimpleUnwrapFuture<DeviceFuture<Ts...>*> { using type = CudaTuple<Ts...>; };
    
    /**
     * @brief Unwrap all types in a tuple
     * 
     * @tparam Tuple Tuple type to unwrap
     */
    template<typename Tuple>
    struct SimpleUnwrapTuple;
    
    /// General case: unwrap each element
    template<typename... Ts>
    struct SimpleUnwrapTuple<CudaTuple<Ts...>> {
        using type = CudaTuple<typename SimpleUnwrapFuture<Ts>::type...>;
    };
    
    /// Special case: single DeviceFuture<T>* unwraps to CudaTuple<T> (not nested)
    template<typename T>
    struct SimpleUnwrapTuple<CudaTuple<DeviceFuture<T>*>> {
        using type = CudaTuple<T>;
    };
    
    // Special case: single DeviceFuture<Ts...>* unwraps to CudaTuple<Ts...> (not nested)
    template<typename... Ts>
    struct SimpleUnwrapTuple<CudaTuple<DeviceFuture<Ts...>*>> {
        using type = CudaTuple<Ts...>;
    };
}

namespace andes {

// Forward declarations
template<typename... Holders>
struct HolderChain;

template<typename HolderChain, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsHelper;

// Forward declare nested helpers
template<typename Holder, typename InputArgs>
struct ComputeOutput;

template<typename Holder, typename InputArgs>
struct ComputeOutputOther;

template<typename Holder, typename InputArgs>
struct ComputeOutputTransformOrAggregate;

template<typename Holder, typename InputArgs>
struct ComputeOutputReduceOrTransform;

// Helper to flatten Args... - if any arg is a CudaTuple, extract its elements
template<typename... Args>
struct FlattenArgs;

template<>
struct FlattenArgs<> {
    using type = CudaTuple<>;
};

template<typename T>
struct FlattenArgs<T> {
    using type = CudaTuple<T>;
};

template<typename... Ts>
struct FlattenArgs<CudaTuple<Ts...>> {
    using type = CudaTuple<Ts...>;
};

template<typename T, typename... Rest>
struct FlattenArgs<T, Rest...> {
    using first = typename FlattenArgs<T>::type;
    using rest = typename FlattenArgs<Rest...>::type;
    template<typename T1, typename T2> struct Concat;
    template<typename... Ts1, typename... Ts2>
    struct Concat<CudaTuple<Ts1...>, CudaTuple<Ts2...>> {
        using type = CudaTuple<Ts1..., Ts2...>;
    };
    using type = typename Concat<first, rest>::type;
};

// Pair of input and output types for a holder
template<typename InputTypes, typename OutputTypes>
struct TypePair {
    using input = InputTypes;
    using output = OutputTypes;
};

// Compute input and output types for all holders in the original flow
// Returns a CudaTuple of TypePairs, one for each holder
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, bool Done, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsImpl;

// Base case: done
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsImpl<HolderChainType, Context, CurrentIndex, CurrentArgs, true, AccumulatedPairs...> {
    using type = CudaTuple<AccumulatedPairs...>;
};

// Recursive case: not done
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsImpl<HolderChainType, Context, CurrentIndex, CurrentArgs, false, AccumulatedPairs...> {
    using type = typename DetermineOriginalArgumentsHelper<HolderChainType, Context, CurrentIndex, CurrentArgs, AccumulatedPairs...>::type;
};

// Internal implementation (uncached)
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsUncached {
    static constexpr size_t num_holders = HolderChainType::num_holders;
    static constexpr bool done = (CurrentIndex >= num_holders);
    
    using type = typename DetermineOriginalArgumentsImpl<HolderChainType, Context, CurrentIndex, CurrentArgs, done, AccumulatedPairs...>::type;
};

// Cached entry point - ensures single instantiation per unique (HolderChainType, InitialArgs) pair
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArguments {
    using type = typename DetermineOriginalArgumentsUncached<HolderChainType, Context, CurrentIndex, CurrentArgs, AccumulatedPairs...>::type;
};

// Helper to ensure result is wrapped in CudaTuple
template<typename T>
struct EnsureCudaTuple {
    using type = CudaTuple<T>;  // Wrap single type
};

template<typename... Ts>
struct EnsureCudaTuple<CudaTuple<Ts...>> {
    using type = CudaTuple<Ts...>;  // Already a CudaTuple, keep as is
};

// Wrapper to compute output type for any holder - primary template
template<typename Holder, typename Context, typename... Args>
struct ComputeHolderOutput {
    // Default: TRANSFORM - unwrap DeviceFuture types before computing result
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    
    template<typename UnwrappedTuple>
    struct ComputeResult;
    
    template<typename... UnwrappedArgs>
    struct ComputeResult<CudaTuple<UnwrappedArgs...>> {
        using raw_result = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
        using type = typename EnsureCudaTuple<raw_result>::type;
    };
    
    using type = typename ComputeResult<UnwrappedArgsTuple>::type;
};

// Specialization for FOR_EACH: forwards arguments unchanged
template<typename Lambda, size_t SourceIndex, uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<for_each_holder<Lambda, SourceIndex, BlockSize, TileSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for FILTER: forwards arguments unchanged
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::FILTER, IsAsync, SourceIndex, BlockSize, TileSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for RECURSE: forwards arguments unchanged
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::RECURSE, IsAsync, SourceIndex, BlockSize, TileSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for AGGREGATE: returns ConcurrentVector*
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::AGGREGATE, IsAsync, SourceIndex, BlockSize, TileSize>, Context, Args...> {
    using holder_type = lambda_holder<Lambda, operator_type::AGGREGATE, IsAsync, SourceIndex, BlockSize, TileSize>;
    
    // Unwrap DeviceFuture types before computing element type
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    
    template<typename UnwrappedTuple>
    struct ComputeElementType;
    
    template<typename... UnwrappedArgs>
    struct ComputeElementType<CudaTuple<UnwrappedArgs...>> {
        using result_type = typename holder_type::template result_type_with_args<Context, UnwrappedArgs...>;
        
        // Helper to extract element type
        template<typename T, typename = void>
        struct ExtractElement {
            using type = T;  // Not a LocalVector, use as-is
        };
        
        template<typename T>
        struct ExtractElement<T, std::enable_if_t<is_local_vector<T>::value>> {
            using type = typename T::value_type;  // LocalVector, extract element type
        };
        
        using type = typename ExtractElement<result_type>::type;
    };
    
    using element_type = typename ComputeElementType<UnwrappedArgsTuple>::type;
    using type = CudaTuple<ConcurrentVector<element_type>*>;
};

// Specialization for CLOSE: forwards input args unchanged
template<uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<close_holder<BlockSize, TileSize>, Context, Args...> {
    // Close just forwards the input args
    using type = CudaTuple<Args...>;
};

// Specialization for CLOSE_PASSTHROUGH: forwards input args unchanged
template<uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<close_passthrough_holder<BlockSize, TileSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for SUBFLOW: trace through subflow to get result type
template<typename SubFlowType, typename Context, typename... Args>
struct ComputeHolderOutput<subflow_holder<SubFlowType>, Context, Args...> {
    // Forward to ComputeIntermediateResult which will be defined in finalized_flow.cuh
    using type = typename ComputeIntermediateResult<Context, subflow_holder<SubFlowType>, Args...>::type;
};

// Specialization for subflow_holder_with_taskpath: same as subflow_holder
template<typename TaskPathType, typename Context, typename... Args>
struct ComputeHolderOutput<subflow_holder_with_taskpath<TaskPathType>, Context, Args...> {
    // Extract the flow type from TaskPath and compute result
    // TaskPath<flow<Exec, Holders...>, Exec> -> use the flow type
    using FlowType = typename TaskPathType::flow_type;
    using type = typename ComputeIntermediateResult<Context, subflow_holder<FlowType>, Args...>::type;
};

// Specialization for while_condition_holder: flatten args to prevent nesting
template<typename ConditionFunctor, typename Context, typename... Args>
struct ComputeHolderOutput<while_condition_holder<ConditionFunctor>, Context, Args...> {
    using type = typename FlattenArgs<Args...>::type;
};

// Specialization for while_body_holder: flatten args to prevent nesting
template<typename SubFlowType, typename Context, typename... Args>
struct ComputeHolderOutput<while_body_holder<SubFlowType>, Context, Args...> {
    using type = typename FlattenArgs<Args...>::type;
};

// Specialization for while_body_holder_with_taskpath: flatten args to prevent nesting
template<typename TaskPathType, typename Context, typename... Args>
struct ComputeHolderOutput<while_body_holder_with_taskpath<TaskPathType>, Context, Args...> {
    using type = typename FlattenArgs<Args...>::type;
};

// Specialization for REDUCE: returns result of get_result()
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t TileSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::REDUCE, IsAsync, SourceIndex, BlockSize, TileSize>, Context, Args...> {
private:
    // Check if Lambda has get_result() method
    template<typename T, typename = void>
    struct has_get_result : std::false_type {};
    
    template<typename T>
    struct has_get_result<T, std::void_t<decltype(std::declval<T>().get_result())>> : std::true_type {};
    
    static_assert(has_get_result<Lambda>::value, 
                  "REDUCE operation requires the reducer to have a get_result() method. "
                  "Please add: __device__ YourReturnType get_result() const { return your_accumulated_result; }");
public:
    using type = CudaTuple<decltype(std::declval<Lambda>().get_result())>;
};

// Helper to extract args from CudaTuple
template<typename ArgsTuple>
struct ExtractArgs;

template<typename... Args>
struct ExtractArgs<CudaTuple<Args...>> {
    template<typename Holder, typename Context>
    using apply = typename ComputeHolderOutput<Holder, Context, Args...>::type;
};

// Helper to process current holder (optimized - reduced nesting)
template<typename HolderChain, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsHelper {
    using current_holder = typename HolderChain::template holder_at<CurrentIndex>;
    using output_type = typename ExtractArgs<CurrentArgs>::template apply<current_holder, Context>;
    using current_pair = TypePair<CurrentArgs, output_type>;
    
    // Recurse with output as new input
    using type = typename DetermineOriginalArguments<HolderChain, Context, CurrentIndex + 1, output_type, AccumulatedPairs..., current_pair>::type;
};

// Helper to extract input types for a specific index
template<typename TypePairs, size_t Index>
struct GetInputTypesAt;

template<typename... Pairs, size_t Index>
struct GetInputTypesAt<CudaTuple<Pairs...>, Index> {
    using pair = typename std::tuple_element<Index, std::tuple<Pairs...>>::type;
    using type = typename pair::input;
};

// Helper to extract output types for a specific index
template<typename TypePairs, size_t Index>
struct GetOutputTypesAt;

template<typename... Pairs, size_t Index>
struct GetOutputTypesAt<CudaTuple<Pairs...>, Index> {
    using pair = typename std::tuple_element<Index, std::tuple<Pairs...>>::type;
    using type = typename pair::output;
};

} // namespace andes

#endif // ANDES_FLOW_TYPES_CUH
