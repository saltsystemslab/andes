// SPDX-License-Identifier: BSD-3-Clause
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
 * 1. Caching Layer: DetermineOriginalArgumentsLegacy uses a cached entry point to ensure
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
 * 5. Linear Type Computation: DetermineOriginalArgumentsLegacy computes all input/output types
 *    in O(n) single pass, replacing the O(n²) TraceToStepWithContext system
 */

#include <andes/utils/tuple.cuh>
#include <andes/utils/pack_element.cuh>
#include <andes/utils/longchain_meta.cuh>
#include <andes/utils/local_vector.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/aggregate_hash_table.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/dummy_context.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/holder_chain.cuh>
#include <andes/core/det_aggregate_view.cuh>  // for det_agg_element_of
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
struct DetermineOriginalArgumentsHelperLegacy;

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

// Pair of input and output types for a holder, plus carried_type at this position
template<typename InputTypes, typename OutputTypes, typename CarriedType = CudaTuple<>>
struct TypePair {
    using input = InputTypes;
    using output = OutputTypes;
    using carried = CarriedType;
};

// Compute input and output types for all holders in the original flow
// Returns a CudaTuple of TypePairs, one for each holder
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, bool Done, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsImplLegacy;

// Base case: done
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsImplLegacy<HolderChainType, Context, CurrentIndex, CurrentArgs, true, AccumulatedPairs...> {
    using type = CudaTuple<AccumulatedPairs...>;
};

// Recursive case: not done
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsImplLegacy<HolderChainType, Context, CurrentIndex, CurrentArgs, false, AccumulatedPairs...> {
    using type = typename DetermineOriginalArgumentsHelperLegacy<HolderChainType, Context, CurrentIndex, CurrentArgs, AccumulatedPairs...>::type;
};

// Internal implementation (uncached)
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsUncachedLegacy {
    static constexpr size_t num_holders = HolderChainType::num_holders;
    static constexpr bool done = (CurrentIndex >= num_holders);
    
    using type = typename DetermineOriginalArgumentsImplLegacy<HolderChainType, Context, CurrentIndex, CurrentArgs, done, AccumulatedPairs...>::type;
};

// Cached entry point - ensures single instantiation per unique (HolderChainType, InitialArgs) pair
template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsLegacy {
    using type = typename DetermineOriginalArgumentsUncachedLegacy<HolderChainType, Context, CurrentIndex, CurrentArgs, AccumulatedPairs...>::type;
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

// ─── Deferred signature check for passthrough specializations ────────
// FOR_EACH / FILTER / RECURSE / WAVE / FRONTIER all forward Args...
// unchanged and bypass `Holder::result_type_with_args`. To still emit a
// friendly diagnostic on signature mismatch we run `assert_callable`
// here, but first unwrap any `DeviceFuture<T>*` → `T` via
// `SimpleUnwrapTuple` so the probe sees the same Args the lambda
// actually receives at runtime — matching what the primary
// ComputeHolderOutput template does before invoking
// `result_type_with_args`. Without this unwrap the trace probes with
// raw wrapped Args and false-positives on legitimate code.

template<typename Lambda, typename Context, typename UnwrappedTuple>
struct unwrapped_assert_callable;

template<typename Lambda, typename Context, typename... UnwrappedArgs>
struct unwrapped_assert_callable<Lambda, Context, CudaTuple<UnwrappedArgs...>> {
    using ok = typename ::andes::diagnostics::assert_callable<
        Lambda, Context, UnwrappedArgs...>::ok;
};

// Lazy diagnostic dispatch — only instantiates assert_callable on the
// false branch, so a monadic-callable lambda doesn't trigger the
// non-monadic-shape static_assert. Used by FILTER and FOR_EACH specs below.
template<bool MonadicOk, typename Lambda, typename Context, typename... U>
struct filter_signature_dispatch {
    using ok = typename ::andes::diagnostics::assert_callable<Lambda, Context, U...>::ok;
};
template<typename Lambda, typename Context, typename... U>
struct filter_signature_dispatch<true, Lambda, Context, U...> {
    using ok = std::true_type;
};

// Specialization for FOR_EACH: forwards arguments unchanged.
//
// Monadic-aware: if the holder's lift_for_each_dispatch_v matches and the
// lambda is callable against the unwrapped value type, skip the diagnostic.
// Reuses filter_signature_dispatch to defer assert_callable instantiation.
template<typename Lambda, size_t SourceIndex, uint32_t BlockSize, bool MayBeEmpty, bool MaySmemAlloc, typename Context, typename... Args>
struct ComputeHolderOutput<for_each_holder<Lambda, SourceIndex, BlockSize, MayBeEmpty, MaySmemAlloc>, Context, Args...> {
    using HolderT = for_each_holder<Lambda, SourceIndex, BlockSize, MayBeEmpty, MaySmemAlloc>;
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    template<typename Tup> struct dispatch;
    template<typename... U>
    struct dispatch<CudaTuple<U...>> {
        static constexpr bool monadic_ok =
            HolderT::template lift_for_each_dispatch_v<U...>
            && HolderT::template is_callable_with_context<Context, U...>;
        using ok = typename filter_signature_dispatch<monadic_ok, Lambda, Context, U...>::ok;
    };
    using _signature_check = typename dispatch<UnwrappedArgsTuple>::ok;
    using type = CudaTuple<Args...>;
};

// Specialization for FILTER: forwards arguments unchanged.
//
// Monadic-aware: when the holder's lift_filter_dispatch_v matches (single
// monadic arg, MonadPlus) and the lambda is callable against the unwrapped
// value type, skip the diagnostic — the holder's apply() will route through
// the lift. Otherwise fall through to assert_callable, which fires the
// friendly diagnostic against the original args.
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::FILTER, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    using HolderT = lambda_holder<Lambda, operator_type::FILTER, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>;
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    template<typename Tup> struct dispatch;
    template<typename... U>
    struct dispatch<CudaTuple<U...>> {
        static constexpr bool monadic_ok =
            HolderT::template lift_filter_dispatch_v<U...>
            && HolderT::template is_callable_with_context<Context, U...>;
        using ok = typename filter_signature_dispatch<monadic_ok, Lambda, Context, U...>::ok;
    };
    using _signature_check = typename dispatch<UnwrappedArgsTuple>::ok;
    using type = CudaTuple<Args...>;
};

// Specialization for SCAN: downstream receives (exclusive_prefix, value), both of
// the reducer's value_type.
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::SCAN, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    using value_type = typename Lambda::value_type;
    using type = CudaTuple<value_type, value_type>;
};

// Specialization for REDUCE_BY_KEY: downstream receives (key, reduced_value).
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::REDUCE_BY_KEY, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    static_assert(sizeof...(Args) == 2, ".reduce_by_key() expects the preceding op to produce a (key, value) pair."
                  " If that op is a [] __device__ lambda, give it a trailing return type (nvcc hides a __device__ lambda's deduced return type from the host-side type trace): [] __device__ (auto&, uint32_t id) -> CudaTuple<uint32_t, uint32_t> { ... }, or use [] __host__ __device__ or a struct functor.");
    using key_type = std::decay_t<::andes::pack_element_t<0, Args...>>;
    using type = CudaTuple<key_type, typename Lambda::value_type>;
};

// Specialization for SORT: downstream receives (sorted_position, key[, value]).
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::SORT, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    static_assert(sizeof...(Args) == 1 || sizeof...(Args) == 2,
                  ".sort() expects the preceding op to produce a key or a (key, value) pair."
                  " If that op is a [] __device__ lambda, give it a trailing return type (nvcc hides a __device__ lambda's deduced return type from the host-side type trace): [] __device__ (auto&, uint32_t id) -> CudaTuple<uint32_t, uint32_t> { ... }, or use [] __host__ __device__ or a struct functor.");
    using type = CudaTuple<uint64_t, std::decay_t<Args>...>;   // (sorted_position, key[, value])
};

// Specialization for SORT_CMP: downstream receives (sorted_position, element values...).
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::SORT_CMP, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    static_assert(sizeof...(Args) >= 1, ".sort_comparator() expects the preceding op to produce an element");
    using type = CudaTuple<uint64_t, std::decay_t<Args>...>;
};

// Specialization for RECURSE.
//
// Two concerns merge here:
//
//   1. Output type follows the body's return (NOT the args). This is
//      load-bearing for deterministic_reduce / deterministic_aggregate
//      after a recurse — the body returns a value per ctx.subtask spawn
//      and that value flows to the reducer / aggregate. A pass-through-
//      args variant would force every chain to inject a transform to
//      surface the body's result.
//
//   2. Monadic-aware input: a single Maybe-arg from the parent chain
//      is unwrapped to its value_type before instantiating the body's
//      return type, so a monadic recurse lambda is type-checked against
//      the raw value type rather than the wrapped one. Matches the
//      runtime unwrap in task.cuh's RECURSE branch via
//      lambda_holder::apply_recurse_lifted. The signature check is
//      gated behind filter_signature_dispatch so the non-monadic-shape
//      assert doesn't fire on monadic-callable lambdas.
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::RECURSE, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    using HolderT = lambda_holder<Lambda, operator_type::RECURSE, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>;
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    // PCT-style monad-unwrap helper (lazy — value_type only accessed on
    // the is-monadic specialization, so non-monadic T doesn't require
    // monad_traits<T> to be defined).
    template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
    struct UnwrapOne { using type = T; };
    template<typename T>
    struct UnwrapOne<T, true> {
        using type = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
    };

    template<typename Tup> struct dispatch;
    template<typename... U>
    struct dispatch<CudaTuple<U...>> {
        static constexpr bool monadic_ok =
            HolderT::template lift_recurse_dispatch_v<U...>
            && HolderT::template is_callable_with_context<Context, U...>;
        using ok = typename filter_signature_dispatch<monadic_ok, Lambda, Context, U...>::ok;
    };
    using _signature_check = typename dispatch<UnwrappedArgsTuple>::ok;

    // Pick the effective args we pass to result_type_with_args:
    //   - non-monadic recurse: raw UnwrappedArgs (matches upstream)
    //   - monadic-callable recurse: monad-unwrapped (so the body's
    //     return type is computed against inner T, not Maybe<T>)
    //
    // Gated on lift_recurse_dispatch_v so a lambda that explicitly
    // takes the wrapped form (no monadic lift) stays on the raw path
    // — unconditionally unwrapping would static_assert away those
    // users.
    template<typename Tup> struct ChooseEffectiveArgs;
    template<typename... U>
    struct ChooseEffectiveArgs<CudaTuple<U...>> {
        static constexpr bool use_monadic = HolderT::template lift_recurse_dispatch_v<U...>;
        // UnwrapOne is PCT-gated on is_monadic_v so the unwrap branch is
        // safe to mention even when use_monadic is false (it'll just yield
        // the raw type for non-monadic Us).
        using type = std::conditional_t<
            use_monadic,
            CudaTuple<typename UnwrapOne<U>::type...>,
            CudaTuple<U...>>;
    };
    using EffectiveArgsTuple = typename ChooseEffectiveArgs<UnwrappedArgsTuple>::type;

    // Body's return type computed against the effective args, then
    // wrapped in a CudaTuple if the body returned a scalar.
    template<typename EffTuple>
    struct ComputeResult;
    template<typename... E>
    struct ComputeResult<CudaTuple<E...>> {
        using raw_result = typename HolderT::template result_type_with_args<Context, E...>;
        using type = typename EnsureCudaTuple<raw_result>::type;
    };

    using type = typename ComputeResult<EffectiveArgsTuple>::type;
};

// Helper: detect single monadic arg in a pack and produce the unwrapped tuple.
// Used by WAVE/FRONTIER to skip signature-diagnostic when the user lambda is
// callable against the inner value type.
//
// The inner UnwrapOne dispatch must use class-template-partial-specialization
// rather than std::conditional_t on monad_traits<T>::value_type, because the
// conditional eagerly instantiates both branches — and monad_traits<T> is
// **undefined** for non-monadic T (e.g. uint32_t). The PCT pattern lets us
// reach value_type only on the is-monadic specialization.
template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
struct UnwrapSingleMonadicOne { using type = T; };
template<typename T>
struct UnwrapSingleMonadicOne<T, true> {
    using type = typename ::andes::monad_traits<
        std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
};

template<typename Tup> struct UnwrapSingleMonadic { using type = Tup; static constexpr bool unwrapped = false; };
template<typename T>
struct UnwrapSingleMonadic<CudaTuple<T>> {
    static constexpr bool unwrapped = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>;
    using type = CudaTuple<typename UnwrapSingleMonadicOne<T>::type>;
};

// Specialization for WAVE.
//
// Monadic-aware: if the parent delivers a single Maybe-arg, unwrap to value
// type for both the lambda's signature check and the downstream chain type.
template<typename Lambda, typename Selector, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<wave_holder<Lambda, Selector, BlockSize>, Context, Args...> {
    using OuterTuple = CudaTuple<Args...>;
    using PreUnwrap = typename SimpleUnwrapTuple<OuterTuple>::type;
    using MaybeUnwrapped = UnwrapSingleMonadic<PreUnwrap>;
    using EffectiveTuple = typename MaybeUnwrapped::type;

    template<typename Tup> struct dispatch;
    template<typename... U>
    struct dispatch<CudaTuple<U...>> {
        static constexpr bool monadic_ok =
            MaybeUnwrapped::unwrapped
            && std::is_invocable_v<Lambda, Context&, U...>;
        using ok = typename filter_signature_dispatch<monadic_ok, Lambda, Context, U...>::ok;
    };
    using _signature_check = typename dispatch<EffectiveTuple>::ok;
    using type = std::conditional_t<MaybeUnwrapped::unwrapped, EffectiveTuple, CudaTuple<Args...>>;
};

// Specialization for FRONTIER: same monadic treatment of the INPUT as WAVE,
// but the output is the functor's result: each surviving entry hands its
// return value (make_arg_pack(result), frontier_kernel) to the next stage. (It
// used to be declared as the frontier's input args: a close after a frontier
// then sized its metadata for the args while storing the result -- a larger
// result overran the close's winner flag and the close fired again.)
template<typename Lambda, typename CapacityFunctor, uint32_t BlockSize, uint32_t Saturate, uint32_t Grain, typename Context, typename... Args>
struct ComputeHolderOutput<frontier_holder<Lambda, CapacityFunctor, BlockSize, Saturate, Grain>, Context, Args...> {
    using OuterTuple = CudaTuple<Args...>;
    using PreUnwrap = typename SimpleUnwrapTuple<OuterTuple>::type;
    using MaybeUnwrapped = UnwrapSingleMonadic<PreUnwrap>;
    using EffectiveTuple = typename MaybeUnwrapped::type;

    template<typename Tup> struct dispatch;
    template<typename... U>
    struct dispatch<CudaTuple<U...>> {
        static constexpr bool monadic_ok =
            MaybeUnwrapped::unwrapped
            && std::is_invocable_v<Lambda, Context&, U...>;
        using ok = typename filter_signature_dispatch<monadic_ok, Lambda, Context, U...>::ok;
    };
    using _signature_check = typename dispatch<EffectiveTuple>::ok;
    using CallTuple = std::conditional_t<MaybeUnwrapped::unwrapped, EffectiveTuple, PreUnwrap>;
    template<typename Tup> struct result_of;
    template<typename... U>
    struct result_of<CudaTuple<U...>> {
        using type = typename EnsureCudaTuple<std::decay_t<std::invoke_result_t<Lambda&, Context&, U...>>>::type;
    };
    using type = typename result_of<CallTuple>::type;
};

// Specialization for AGGREGATE: returns ConcurrentVector*
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::AGGREGATE, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    using holder_type = lambda_holder<Lambda, operator_type::AGGREGATE, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>;
    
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

// Specialization for CARRY (lambda_holder): output is the passthrough tuple (second element)
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::CARRY, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>, Context, Args...> {
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    template<typename UnwrappedTuple>
    struct ComputeResult;

    template<typename... UnwrappedArgs>
    struct ComputeResult<CudaTuple<UnwrappedArgs...>> {
        using nested = typename lambda_holder<Lambda, operator_type::CARRY, IsAsync, SourceIndex, BlockSize, MinBlock, MaxBlock>::template result_type_with_args<Context, UnwrappedArgs...>;
        // nested is CudaTuple<CudaTuple<Carried...>, CudaTuple<Passthrough...>>
        // Extract second element (passthrough)
        using type = std::decay_t<decltype(std::declval<nested>().template get<1>())>;
    };

    using type = typename ComputeResult<UnwrappedArgsTuple>::type;
};

// Helper to extract carried type from CARRY lambda result (first element)
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, typename Context, typename... Args>
struct ExtractCarriedFromCarryHolder {
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    template<typename UnwrappedTuple>
    struct Impl;

    template<typename... UnwrappedArgs>
    struct Impl<CudaTuple<UnwrappedArgs...>> {
        using nested = typename lambda_holder<Lambda, operator_type::CARRY, IsAsync, SourceIndex, BlockSize>::template result_type_with_args<Context, UnwrappedArgs...>;
        using type = std::decay_t<decltype(std::declval<nested>().template get<0>())>;
    };

    using type = typename Impl<UnwrappedArgsTuple>::type;
};

// Specialization for CARRY: forwards arguments unchanged
template<uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<carry_holder<BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for READD: placeholder (real output computed in DetermineOriginalArgumentsHelperLegacy)
template<uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<readd_holder<BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for CLOSE: forwards input args unchanged
template<uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<close_holder<BlockSize>, Context, Args...> {
    // Close just forwards the input args
    using type = CudaTuple<Args...>;
};

// Specialization for CLOSE_PASSTHROUGH: forwards input args unchanged
template<uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<close_passthrough_holder<BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for BUILD_METADATA: passes through args unchanged
template<metadata_type MetaType, size_t MetadataSlot, size_t SourceIndex, typename DataType, uint32_t BlockSize, bool GuaranteedFirst, typename Context, typename... Args>
struct ComputeHolderOutput<metadata_builder_holder<MetaType, MetadataSlot, SourceIndex, DataType, BlockSize, GuaranteedFirst>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for EXTRACT_REDUCER_RESULT: returns reducer result type
template<typename ReducerType, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<extract_reducer_result_holder<ReducerType, BlockSize>, Context, Args...> {
    using type = typename extract_reducer_result_holder<ReducerType, BlockSize>::result_type;
};

// Specialization for AGGREGATE_PASSTHROUGH: passes through args unchanged
template<uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<aggregate_passthrough_holder<BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for EXTRACT_AGGREGATE_RESULT: passthrough. The upstream
// DETERMINISTIC_AGGREGATE already projected to CudaTuple<vec*>; this holder
// just forwards them after freeing metadata.
template<uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<extract_aggregate_result_holder<BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for SET_TABLE_SIZE: passes through args unchanged
template<typename DimsFunctor, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<set_table_size_holder<DimsFunctor, BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for SPAWN_TABLE_INIT: passes through args unchanged
template<size_t SourceIndex, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<spawn_table_init_holder<SourceIndex, BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for INIT_AGGREGATE_TABLE: passes through args unchanged
template<size_t SourceIndex, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<init_aggregate_table_holder<SourceIndex, BlockSize>, Context, Args...> {
    using type = CudaTuple<Args...>;
};

// Specialization for AGGREGATE_BY_KEY: returns hash table pointer
template<typename F, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<aggregate_by_key_holder<F, BlockSize>, Context, Args...> {
    using holder_type = aggregate_by_key_holder<F, BlockSize>;
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    
    template<typename UnwrappedTuple>
    struct ComputeKeyValue;
    
    template<typename... UnwrappedArgs>
    struct ComputeKeyValue<CudaTuple<UnwrappedArgs...>> {
        using result_type = typename holder_type::template result_type_with_args<Context, UnwrappedArgs...>;
        using key_type = std::decay_t<decltype(std::declval<result_type>().template get<0>())>;
        using value_type = std::decay_t<decltype(std::declval<result_type>().template get<1>())>;
    };
    
    using key_type = typename ComputeKeyValue<UnwrappedArgsTuple>::key_type;
    using value_type = typename ComputeKeyValue<UnwrappedArgsTuple>::value_type;
    using table_type = AggregateHashTable<key_type, value_type>;
    using type = CudaTuple<table_type*>;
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
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::REDUCE, IsAsync, SourceIndex, BlockSize>, Context, Args...> {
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

// Specialization for DETERMINISTIC_REDUCE: same shape as REDUCE — returns get_result() type.
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::DETERMINISTIC_REDUCE, IsAsync, SourceIndex, BlockSize>, Context, Args...> {
private:
    template<typename T, typename = void>
    struct has_get_result : std::false_type {};
    template<typename T>
    struct has_get_result<T, std::void_t<decltype(std::declval<T>().get_result())>> : std::true_type {};

    static_assert(has_get_result<Lambda>::value,
                  "DETERMINISTIC_REDUCE requires the reducer to expose get_result() — same contract as reduce().");
public:
    using type = CudaTuple<decltype(std::declval<Lambda>().get_result())>;
};

// Specialization for DETERMINISTIC_AGGREGATE. The lambda has two valid shapes:
//   Phase 1: (ctx, args...) -> T               — one T per leaf
//   Phase 2: (ctx, args...) -> LocalVector<T>* — 0..K Ts per leaf
// In both cases the operator's effective output is a `ConcurrentVector<T>*`
// that downstream consumers see (via EXTRACT_AGGREGATE_RESULT). Strip the
// LocalVector wrapper if present so the projected element type is T either
// way; the runtime handler then dispatches on the raw return type.
template<typename Lambda, bool IsAsync, size_t SourceIndex, uint32_t BlockSize, typename Context, typename... Args>
struct ComputeHolderOutput<lambda_holder<Lambda, operator_type::DETERMINISTIC_AGGREGATE, IsAsync, SourceIndex, BlockSize>, Context, Args...> {
    using lambda_return = decltype(std::declval<Lambda>()(std::declval<Context&>(), std::declval<Args>()...));
    using element_type = typename det_agg_element_of<lambda_return>::type;
    using type = CudaTuple<ConcurrentVector<element_type>*>;
};

// Helper to extract args from CudaTuple
template<typename ArgsTuple>
struct ExtractArgs;

template<typename... Args>
struct ExtractArgs<CudaTuple<Args...>> {
    template<typename Holder, typename Context>
    using apply = typename ComputeHolderOutput<Holder, Context, Args...>::type;
};

// Concat two CudaTuples
template<typename T1, typename T2>
struct ConcatTuples;

template<typename... Ts1, typename... Ts2>
struct ConcatTuples<CudaTuple<Ts1...>, CudaTuple<Ts2...>> {
    using type = CudaTuple<Ts1..., Ts2...>;
};

// Helper to process current holder (optimized - reduced nesting)
// Tracks carried_type through the chain via Context
template<typename HolderChain, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArgumentsHelperLegacy {
    using current_holder = typename HolderChain::template holder_at<CurrentIndex>;
    
    static constexpr bool is_carry = current_holder::operation == operator_type::CARRY;
    static constexpr bool is_readd = current_holder::operation == operator_type::READD;
    
    // Compute output: READD appends carried args, others use normal ComputeHolderOutput
    using normal_output = typename ExtractArgs<CurrentArgs>::template apply<current_holder, Context>;
    using readd_output = typename ConcatTuples<CurrentArgs, typename Context::carried_type>::type;
    using output_type = std::conditional_t<is_readd, readd_output, normal_output>;
    
    // Extract carried type from CARRY lambda result (first element of nested tuple)
    template<typename Holder, typename Args, typename = void>
    struct GetCarryExtract { using type = typename Context::carried_type; };
    
    template<typename L, bool A, size_t S, uint32_t BS, typename... As>
    struct GetCarryExtract<lambda_holder<L, operator_type::CARRY, A, S, BS>, CudaTuple<As...>> {
        using type = typename ExtractCarriedFromCarryHolder<L, A, S, BS, Context, As...>::type;
    };
    
    using next_carried = std::conditional_t<is_carry, typename GetCarryExtract<current_holder, CurrentArgs>::type,
                         std::conditional_t<is_readd, CudaTuple<>, typename Context::carried_type>>;
    
    struct NextContext : Context {
        using carried_type = next_carried;
    };
    
    using current_pair = TypePair<CurrentArgs, output_type, typename Context::carried_type>;
    
    using type = typename DetermineOriginalArgumentsLegacy<HolderChain, NextContext, CurrentIndex + 1, output_type, AccumulatedPairs..., current_pair>::type;
};

// Helper to extract input types for a specific index
template<typename TypePairs, size_t Index>
struct GetInputTypesAt;

template<typename... Pairs, size_t Index>
struct GetInputTypesAt<CudaTuple<Pairs...>, Index> {
    using pair = andes::pack_element_t<Index, Pairs...>;
    using type = typename pair::input;
};

// Helper to extract output types for a specific index
template<typename TypePairs, size_t Index>
struct GetOutputTypesAt;

template<typename... Pairs, size_t Index>
struct GetOutputTypesAt<CudaTuple<Pairs...>, Index> {
    using pair = andes::pack_element_t<Index, Pairs...>;
    using type = typename pair::output;
};

// Helper to get carried_type at a specific index from type pairs
template<typename TypePairs, size_t Index>
struct GetCarriedTypeAt;

template<typename... Pairs, size_t Index>
struct GetCarriedTypeAt<CudaTuple<Pairs...>, Index> {
    using pair = andes::pack_element_t<Index, Pairs...>;
    using type = typename pair::carried;
};


// ---------------------------------------------------------------------------
// DetermineOriginalArguments: input/output TypePair for every holder of a chain.
// The per-holder step is exactly DetermineOriginalArgumentsHelperLegacy's (output
// type, CARRY/READD carried-type tracking), but the chain is walked as a chunked
// left fold (lc::chunked_fold_t) instead of one nested instantiation per holder,
// so arbitrarily long chains stay within the compiler's depth limits.
// ---------------------------------------------------------------------------
template<typename Context, typename CurrentArgs, typename... Pairs>
struct DOAState {
    using context = Context;
    using args = CurrentArgs;
    using pairs = CudaTuple<Pairs...>;
};

template<typename Context, typename Carried>
struct DOANextContext : Context {
    using carried_type = Carried;
};

template<typename State, typename Holder>
struct DOAStep;

template<typename Context, typename CurrentArgs, typename... Pairs, typename current_holder>
struct DOAStep<DOAState<Context, CurrentArgs, Pairs...>, current_holder> {
    static constexpr bool is_carry = current_holder::operation == operator_type::CARRY;
    static constexpr bool is_readd = current_holder::operation == operator_type::READD;

    using normal_output = typename ExtractArgs<CurrentArgs>::template apply<current_holder, Context>;
    using readd_output = typename ConcatTuples<CurrentArgs, typename Context::carried_type>::type;
    using output_type = std::conditional_t<is_readd, readd_output, normal_output>;

    template<typename Holder, typename Args, typename = void>
    struct GetCarryExtract { using type = typename Context::carried_type; };

    template<typename L, bool A, size_t S, uint32_t BS, typename... As>
    struct GetCarryExtract<lambda_holder<L, operator_type::CARRY, A, S, BS>, CudaTuple<As...>> {
        using type = typename ExtractCarriedFromCarryHolder<L, A, S, BS, Context, As...>::type;
    };

    using next_carried = std::conditional_t<is_carry, typename GetCarryExtract<current_holder, CurrentArgs>::type,
                         std::conditional_t<is_readd, CudaTuple<>, typename Context::carried_type>>;

    using current_pair = TypePair<CurrentArgs, output_type, typename Context::carried_type>;
    using type = DOAState<DOANextContext<Context, next_carried>, output_type, Pairs..., current_pair>;
};

// Constant-size fold state (context + current args). The pair list is NOT
// accumulated through the fold (a growing pack makes N intermediate types of
// size 1..N, O(N^2) template storage): the state at chunk boundaries is
// memoized (recursion depth N / kFoldChunk), the state at any index is reached
// by folding <= kFoldChunk steps from its boundary, and the pairs are built once.
template<typename Context, typename CurrentArgs>
struct DOAPos { using context = Context; using args = CurrentArgs; };

template<typename Pos, typename Holder>
struct DOAPosStep {
    using full = DOAStep<DOAState<typename Pos::context, typename Pos::args>, Holder>;
    using type = DOAPos<typename full::type::context, typename full::type::args>;
};

template<typename HolderChainType, typename Context, size_t CurrentIndex, typename CurrentArgs, typename... AccumulatedPairs>
struct DetermineOriginalArguments {
private:
    template<typename HC> struct run;
    template<typename... Hs> struct run<HolderChain<Hs...>> {
        static constexpr size_t N = sizeof...(Hs);
        static constexpr size_t B = CurrentIndex < N ? CurrentIndex : N;
        static constexpr size_t C = lc::kFoldChunk;
        template<size_t K> struct Boundary;
        template<size_t K> struct BoundaryBase { using type = DOAPos<Context, CurrentArgs>; };
        // state just before holder (B + K) for chunk-aligned K
        template<size_t K> struct BoundarySel { using type = typename std::conditional_t<(K == 0), BoundaryBase<K>, Boundary<K>>::type; };
        // chunk boundaries: k = m*C, memoized, depth k / C
        template<size_t K> struct Boundary {
            template<typename L> struct fold;
            template<typename... Rs> struct fold<lc::list<Rs...>> {
                using type = typename lc::fold_flat<DOAPosStep, typename BoundarySel<K - C>::type, Rs...>::type;
            };
            using type = typename fold<lc::slice_t<B + K - C, C, Hs...>>::type;
        };
        template<size_t K> struct At {
            static constexpr size_t base = (K / C) * C;
            template<typename L> struct fold;
            template<typename... Rs> struct fold<lc::list<Rs...>> {
                using type = typename lc::fold_flat<DOAPosStep, typename BoundarySel<base>::type, Rs...>::type;
            };
            using type = typename fold<lc::slice_t<B + base, K - base, Hs...>>::type;
        };
        template<size_t K> struct PairAt {
            using pos = typename At<K>::type;
            using type = typename DOAStep<DOAState<typename pos::context, typename pos::args>,
                                          andes::pack_element_t<B + K, Hs...>>::current_pair;
        };
        template<size_t... K>
        static CudaTuple<AccumulatedPairs..., typename PairAt<K>::type...> build(std::index_sequence<K...>);
        using type = decltype(build(std::make_index_sequence<N - B>{}));
    };
public:
    using type = typename run<HolderChainType>::type;
};

} // namespace andes

#endif // ANDES_FLOW_TYPES_CUH
