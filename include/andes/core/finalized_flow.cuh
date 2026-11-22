// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file finalized_flow.cuh
 * @brief Finalized flow execution with submission and result handling
 * 
 * Provides FinalizedFlow and FinalizedFlowWithResult classes for executing
 * flows after they've been built. Handles task path creation, submission,
 * and result retrieval.
 */

#ifndef andes_FINALIZED_FLOW_CUH
#define andes_FINALIZED_FLOW_CUH

#include <andes/utils/flow_profile.cuh>
#include <andes/utils/pdl.cuh>
#include <andes/utils/lazy_seed.cuh>
#include <andes/utils/longchain_meta.cuh>
#include <memory>
#include <cuda_runtime.h>
#include <andes/core/flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/core/submission_handle.cuh>
#include <andes/core/timed_flow.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/submit_autotune.cuh>

namespace andes {

// ─── ANDES_STATS per-group flow report ─────────────────────────────────────
// Enumerate a flow's TaskPath fused groups (the "blocks of tasks") host-side at
// submit: render each group's holders and statically determine which kernel it
// dispatches (typed_reduce / typed_close / generic) plus the block size the
// kernel launches with. Registered into FlowStatsRegistry; print_stats() reads
// it and attaches measured occupancy per group.
namespace stats_detail {

// Render one group's holders (its HolderChain HC) to indented text lines.
template<typename HC, size_t... Is>
inline void render_group_holders_impl(std::string& out, std::index_sequence<Is...>) {
    ([&]{
        using H = typename HC::template holder_at<Is>;
        andes::autotune_detail::HolderInfo info =
            andes::autotune_detail::describe_holder<H>((int)Is, {});
        andes::autotune_detail::OpInfo oi = andes::autotune_detail::classify_op(info.op_kind);
        if (oi.cls == andes::autotune_detail::OpClass::Injected) return;  // hide internal ops
        const char* method = oi.method ? oi.method : "<op>";
        out += "        [" + std::to_string((int)Is) + "] ";
        std::string m = method;
        out += m;
        if (m.size() < 12) out += std::string(12 - m.size(), ' ');
        if (info.functor_typename != "<no-functor>" && !info.functor_typename.empty()) {
            std::string fn = info.functor_typename;
            if (fn.size() > 48) fn = fn.substr(0, 45) + "...";
            out += " " + fn;
        }
        out += "\n";
    }(), ...);
}

template<typename TaskPathType, size_t Index>
inline FlowGroupEntry describe_group() {
    using FGT = typename TaskPathType::fused_groups_type;
    using FG  = std::decay_t<decltype(std::declval<FGT>().template get<Index>())>;
    using HC  = std::decay_t<decltype(HolderChain(std::declval<FG>()))>;
    FlowGroupEntry e;
    render_group_holders_impl<HC>(e.holders, std::make_index_sequence<HC::num_holders>{});
    e.kernel_kind = (int)chain_kernel_kind<HC>();
    constexpr uint32_t bs =
        std::decay_t<decltype(std::declval<HC>().holders.template get<0>())>::block_size;
    e.launch_block = (bs == 1u)
        ? (uint32_t)TaskPathType::executor_type::ExecutorBlockSize : bs;
    return e;
}

template<typename TaskPathType, size_t... Is>
inline void describe_groups_impl(FlowEntry& fe, std::index_sequence<Is...>) {
    (fe.groups.push_back(describe_group<TaskPathType, Is>()), ...);
}

template<typename FlowType, typename ExecutorType>
inline void register_flow_groups_for_stats() {
    using TaskPathType = TaskPath<FlowType, ExecutorType>;
    FlowEntry fe;
    describe_groups_impl<TaskPathType>(
        fe, std::make_index_sequence<TaskPathType::task_count>{});
    std::string sig;
    for (const auto& g : fe.groups)
        sig += g.holders + "|" + std::to_string(g.kernel_kind) + "@" + std::to_string(g.launch_block);
    FlowStatsRegistry::instance().register_flow(sig, std::move(fe));
}

}  // namespace stats_detail

/**
 * @brief Unwrap DeviceFuture pointer types to their contained types
 * 
 * @tparam T Type to unwrap
 */
template<typename T>
struct UnwrapFutureType {
    using type = T;  ///< Default: not a future, keep as is
};

template<typename... Ts>
struct UnwrapFutureType<DeviceFuture<Ts...>*> {
    using type = CudaTuple<Ts...>;  ///< DeviceFuture<Ts...>* -> CudaTuple<Ts...>
};

/**
 * @brief Concatenate multiple CudaTuples into one
 * 
 * @tparam Tuples CudaTuple types to concatenate
 */
template<typename... Tuples>
struct ConcatCudaTuples;

template<>
struct ConcatCudaTuples<> {
    using type = CudaTuple<>;
};

template<typename... Ts>
struct ConcatCudaTuples<CudaTuple<Ts...>> {
    using type = CudaTuple<Ts...>;
};

template<typename... Ts1, typename... Ts2, typename... Rest>
struct ConcatCudaTuples<CudaTuple<Ts1...>, CudaTuple<Ts2...>, Rest...> {
    using type = typename ConcatCudaTuples<CudaTuple<Ts1..., Ts2...>, Rest...>::type;
};

/**
 * @brief Flatten types by unwrapping and concatenating
 * 
 * Converts each type to CudaTuple if needed, then concatenates all.
 * Optimized single-pass algorithm.
 * 
 * @tparam Ts Types to flatten
 */
template<typename... Ts>
struct FlattenTypes {
    template<typename T>
    struct ToCudaTuple {
        using type = CudaTuple<T>;
    };
    
    template<typename... Us>
    struct ToCudaTuple<CudaTuple<Us...>> {
        using type = CudaTuple<Us...>;
    };
    
    using type = typename ConcatCudaTuples<typename ToCudaTuple<Ts>::type...>::type;
};

/**
 * @brief Unwrap all future types in a CudaTuple and flatten
 * 
 * @tparam Tuple CudaTuple containing potentially wrapped types
 */
template<typename Tuple>
struct UnwrapFutureTypes;

template<typename... Ts>
struct UnwrapFutureTypes<CudaTuple<Ts...>> {
    using type = typename FlattenTypes<typename UnwrapFutureType<Ts>::type...>::type;
};

/**
 * @brief Extract types from CudaTuple
 * 
 * @tparam T CudaTuple type
 */
template<typename T> 
struct ExtractCudaTupleTypes;

template<typename... Ts>
struct ExtractCudaTupleTypes<CudaTuple<Ts...>> {
    using tuple_type = std::tuple<Ts...>;
};

/// Helper to unwrap SubmissionHandle to its result types
template<typename T>
struct UnwrapSubmissionHandle {
    using type = T;  // Default: not a SubmissionHandle
};

template<typename... ResultTypes>
struct UnwrapSubmissionHandle<SubmissionHandle<ResultTypes...>> {
    // Always return individual types, not wrapped in CudaTuple
    using type = std::tuple<ResultTypes...>;
};

// Helper to flatten a tuple of types (some may be tuples themselves)
template<typename... Ts>
struct FlattenTuple;

template<>
struct FlattenTuple<> {
    using type = std::tuple<>;
};

template<typename T, typename... Rest>
struct FlattenTuple<T, Rest...> {
    using rest_flattened = typename FlattenTuple<Rest...>::type;
    using type = decltype(std::tuple_cat(std::declval<std::tuple<T>>(), std::declval<rest_flattened>()));
};

template<typename... Ts, typename... Rest>
struct FlattenTuple<std::tuple<Ts...>, Rest...> {
    using rest_flattened = typename FlattenTuple<Rest...>::type;
    using type = decltype(std::tuple_cat(std::declval<std::tuple<Ts...>>(), std::declval<rest_flattened>()));
};

// Helper to extract Holders from flow<Holders...>
template<typename F>
struct ExtractFlowHolders;

template<typename... Holders>
struct ExtractFlowHolders<flow<Holders...>> {
    using tuple_type = std::tuple<Holders...>;
    static constexpr size_t size = sizeof...(Holders);
};

// Helper to convert CudaTuple<Holders...> to flow<Holders...>
template<typename ExecutorType, typename TupleType>
struct ConvertTupleToFlow;

template<typename ExecutorType, typename... Holders>
struct ConvertTupleToFlow<ExecutorType, CudaTuple<Holders...>> {
    using type = flow<ExecutorType, Holders...>;
};

// Helper to get result type of applying a holder to arguments
template<typename Holder, typename Ctx, typename... Args>
struct ApplyHolder {
    using type = decltype(std::declval<Holder>().apply(std::declval<Ctx&>(), std::declval<Args>()...));
};

// Forward declarations for mutual recursion
template<typename Context, typename FlowType, typename ArgsTuple>
struct TraceFlowTypesHelper;

// Trace through flow chain with actual argument types
template<typename Context, typename FlowType, typename... Args>
struct TraceFlowTypes;

template<typename Context, typename ExecutorType, typename... Args>
struct TraceFlowTypes<Context, flow<ExecutorType>, Args...> {
    // Base case: no holders, return input as CudaTuple
    using type = CudaTuple<Args...>;
};

// Helpers for lazy type computation
template<typename Context, operator_type Op, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl;

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::FOR_EACH, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::REDUCE, Holder, Args...> {
    // Check if callable BEFORE trying to use it
    static_assert(Holder::template is_callable_with_context<Context, Args...>,
        "\n\n"
        "\033[1;31m" // Bold Red
        "================================================================================\n"
        "ERROR: Reduce functor is not callable with the given signature.\n"
        "================================================================================\033[0m\n"
        "\n"
        "Your reducer needs three static methods: identity, combine, commit.\n"
        ".reduce() auto-wraps a bare struct that has them — you don't type\n"
        "ReducerWrapper<> at the call site.\n"
        "\n"
        "\033[1;32mOPTION 1 - Use a canned helper (sum / max / min / bitwise):\033[0m\n"
        "  #include <andes/operations/lambda_reducer.cuh>\n"
        "  flow.reduce(andes::sum_reducer<int>());\n"
        "\n"
        "\033[1;32mOPTION 2 - Define a struct with the three methods:\033[0m\n"
        "  struct MyReducer {\n"
        "    __host__ __device__ static int identity()                 { return 0; }\n"
        "    __device__         static int  combine(int a, int b)      { return a + b; }\n"
        "    __device__         static void commit(int* acc, int v)    { atomicAdd(acc, v); }\n"
        "  };\n"
        "  flow.reduce(MyReducer{});  // auto-wrapped in ReducerWrapper<>\n"
        "\n"
        "\033[1;32mOPTION 3 - Inline with make_reducer (three lambdas):\033[0m\n"
        "  flow.reduce(andes::make_reducer(\n"
        "      []__host__ __device__()                { return 0; },\n"
        "      []__host__ __device__(int a, int b)    { return a + b; },\n"
        "      []__device__         (int* p, int v)   { atomicAdd(p, v); }));\n"
        "\n"
        "================================================================================\n"
    );
    
    using type = CudaTuple<>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::DETERMINISTIC_REDUCE, Holder, Args...> {
    static_assert(Holder::template is_callable_with_context<Context, Args...>,
        "deterministic_reduce: reducer not callable with the given signature. "
        "Same interface as reduce(): provide identity / combine / commit (or use a lambda_reducer helper).");
    using type = CudaTuple<>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::EXTRACT_REDUCER_RESULT, Holder, Args...> {
    using type = typename Holder::result_type;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::AGGREGATE_PASSTHROUGH, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

// DETERMINISTIC_AGGREGATE: compile-time tracing projects to the final
// `ConcurrentVector<T>*` so downstream operators see the right input arg.
// The lambda may return either a scalar T (Phase 1) or a LocalVector<T>*
// (Phase 2 variable contributions) — `det_agg_element_of` strips the
// LocalVector wrapper either way.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::DETERMINISTIC_AGGREGATE, Holder, Args...> {
    static_assert(Holder::template is_callable_with_context<Context, Args...>,
        "deterministic_aggregate: lambda not callable with the given signature. "
        "Expected: (ctx, args...) -> T (Phase 1) or (ctx, args...) -> LocalVector<T>* (Phase 2).");
    using lambda_return = decltype(std::declval<decltype(Holder::lambda)>()(
        std::declval<Context&>(), std::declval<Args>()...));
    using element_type = typename det_agg_element_of<lambda_return>::type;
    using type = CudaTuple<ConcurrentVector<element_type>*>;
};

// EXTRACT_AGGREGATE_RESULT just forwards its input args — the upstream
// DETERMINISTIC_AGGREGATE already projected to the vector pointer shape.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::EXTRACT_AGGREGATE_RESULT, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

// CLOSE specialization - forwards input args unchanged.
//
// Monadic-aware behavior is in task.cuh: empty Maybe inputs skip
// try_finalize entirely; only present inputs compete for the winner
// slot. The stored type stays Maybe<T> (the winner writes its raw
// Maybe value, guaranteed to be present), so the continuation sees
// Maybe<T> just like the non-monadic path.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::CLOSE, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

// CLOSE_PASSTHROUGH specialization - forwards input args unchanged
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::CLOSE_PASSTHROUGH, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

// SUBFLOW specialization - trace through subflow to get result type.
//
// Monadic-aware: a single Maybe-arg from the parent chain is unwrapped to
// its value_type before tracing the inner flow. The inner is "fresh"
// (non-monadic) with respect to the parent's monad context — design doc
// decision. Matches the runtime unwrap in task.cuh's SUBFLOW branch.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::SUBFLOW, Holder, Args...> {
    using subflow_type = typename std::decay_t<Holder>::SubFlowType_t;
    using subflow_executor = typename subflow_type::executor_type;
    using subflow_chain_type = decltype(std::declval<subflow_type>().to_chain());
    using injected_subflow_chain = typename ApplyMetadataInjectionToTuple<subflow_chain_type>::type;
    using InjectedSubFlowType = typename ConvertTupleToFlow<subflow_executor, injected_subflow_chain>::type;

    static constexpr bool single_monadic_arg =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
    struct UnwrapOne { using type = T; };
    template<typename T>
    struct UnwrapOne<T, true> {
        using type = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
    };

    template<typename Tup> struct TraceWith;
    template<typename... A>
    struct TraceWith<CudaTuple<A...>> {
        using type = typename TraceFlowTypes<Context, InjectedSubFlowType, A...>::type;
    };

    using EffectiveArgsTuple = std::conditional_t<
        single_monadic_arg,
        CudaTuple<typename UnwrapOne<Args>::type...>,
        CudaTuple<Args...>>;

    using type = typename TraceWith<EffectiveArgsTuple>::type;
};

// DEVICE_SUBFLOW: functor returns DeviceFuture<Ts...>*, continuation receives Ts...
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::DEVICE_SUBFLOW, Holder, Args...> {
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    
    template<typename... UnwrappedArgs>
    struct DeduceAndCheck;
    
    template<typename... UnwrappedArgs>
    struct DeduceAndCheck<CudaTuple<UnwrappedArgs...>> {
        static constexpr auto _check = (Holder::template check_return_type<Context, UnwrappedArgs...>(), 0);
        using type = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
    };
    
    using future_ptr_type = typename DeduceAndCheck<UnwrappedArgsTuple>::type;
    // Unwrap: DeviceFuture<Ts...>* -> CudaTuple<Ts...>
    using type = typename SimpleUnwrapTuple<CudaTuple<future_ptr_type>>::type;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::TRANSFORM, Holder, Args...> {
    // Unwrap DeviceFuture types before checking callability
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    
    template<typename... UnwrappedArgs>
    struct CheckCallable;
    
    template<typename... UnwrappedArgs>
    struct CheckCallable<CudaTuple<UnwrappedArgs...>> {
        static constexpr bool value = Holder::template is_callable_with_context<Context, UnwrappedArgs...>;
    };
    
    // Check if callable BEFORE trying to deduce the type
    static_assert(CheckCallable<UnwrappedArgsTuple>::value,
        "\n\n"
        "\033[1;31m" // Bold Red
        "================================================================================\n"
        "ERROR: Transform functor is not callable with the given signature.\n"
        "================================================================================\033[0m\n"
        "\n"
        "Your functor must accept a Context& as the FIRST parameter, followed by args.\n"
        "\n"
        "\033[1;32mEXAMPLE:\033[0m\n"
        "  struct MyFunctor {\n"
        "    template<typename Context>\n"
        "    __device__ CudaTuple<ReturnType> operator()(Context& ctx, ArgType arg) const {\n"
        "      return wrap(result);\n"
        "    }\n"
        "  };\n"
        "\n"
        "\033[1;33mCommon mistakes:\033[0m\n"
        "  \033[31m✗\033[0m Missing Context& parameter as first argument\n"
        "  \033[31m✗\033[0m Wrong number or types of arguments\n"
        "  \033[31m✗\033[0m Missing __device__ qualifier\n"
        "  \033[31m✗\033[0m Missing const qualifier on operator()\n"
        "  \033[31m✗\033[0m Using 'auto' return type in device_subflow functor\n"
        "      (device_subflow functors must have an explicit return type,\n"
        "       e.g. -> DeviceFuture<int>*, not auto)\n"
        "\n"
        "================================================================================\n"
    );
    
    // Use unwrapped args for result type deduction
    template<typename... UnwrappedArgs>
    struct DeduceResultType;
    
    template<typename... UnwrappedArgs>
    struct DeduceResultType<CudaTuple<UnwrappedArgs...>> {
        using type = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
    };
    
    using type = typename DeduceResultType<UnwrappedArgsTuple>::type;
    
    // Validate that the return type is a CudaTuple
    static_assert(is_cuda_tuple<type>::value,
        "\n\n"
        "\033[1;31m" // Bold Red
        "================================================================================\n"
        "ERROR: Transform operation must return a CudaTuple.\n"
        "================================================================================\033[0m\n"
        "\n"
        "Your operator() returns a type that is NOT a CudaTuple.\n"
        "\n"
        "\033[1;32mSOLUTION:\033[0m Wrap your return value(s) with wrap():\n"
        "\n"
        "  \033[31m// WRONG:\033[0m\n"
        "  return 42;\n"
        "\n"
        "  \033[32m// CORRECT:\033[0m\n"
        "  return wrap(42);\n"
        "\n"
        "  \033[32m// Multiple values:\033[0m\n"
        "  return wrap(x, y, z);\n"
        "\n"
        "================================================================================\n"
    );
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::FILTER, Holder, Args...> {
    // FILTER returns same types as input (or empty if filtered out)
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::UNWRAP_OR, Holder, Args...> {
    // Like UNWRAP_PRESENT: strip Maybe<T> -> T. Element count preserved
    // (the holder substitutes the default when empty rather than dropping).
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    template<typename Tup> struct deduce;
    template<typename... UnwrappedArgs>
    struct deduce<CudaTuple<UnwrappedArgs...>> {
        using type = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
    };
    using type = typename deduce<UnwrappedArgsTuple>::type;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::WRAP_IN, Holder, Args...> {
    // Each plain T becomes M<T> via the holder's pure call.
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;
    template<typename Tup> struct deduce;
    template<typename... UnwrappedArgs>
    struct deduce<CudaTuple<UnwrappedArgs...>> {
        using type = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
    };
    using type = typename deduce<UnwrappedArgsTuple>::type;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::UNWRAP_PRESENT, Holder, Args...> {
    // Monadic exit: strip Maybe<T> -> T on the single arg. result_type_with_args
    // on the holder yields CudaTuple<value_type<M>>; SimpleUnwrapTuple unwraps
    // any DeviceFuture wrappers, matching the TRANSFORM trace shape.
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    template<typename Tup> struct deduce;
    template<typename... UnwrappedArgs>
    struct deduce<CudaTuple<UnwrappedArgs...>> {
        using type = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
    };

    using type = typename deduce<UnwrappedArgsTuple>::type;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::BUILD_METADATA, Holder, Args...> {
    using type = CudaTuple<Args...>;  // Pass through
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::AGGREGATE, Holder, Args...> {
    // AGGREGATE returns ConcurrentVector pointer
    using element_type = typename Holder::template result_type_with_args<Context, Args...>;
    using type = CudaTuple<ConcurrentVector<element_type>*>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::WHILE_CONDITION, Holder, Args...> {
    // WHILE_CONDITION normally passes args through. Monadic-aware: a single
    // Maybe-arg from upstream is unwrapped at the loop boundary so the loop
    // body and subsequent iterations run on the raw value type. Matches the
    // "fresh inner" semantic used by SUBFLOW. The runtime WHILE_CONDITION
    // branch performs the matching unwrap (or exits the loop on empty).
    static constexpr bool single_monadic_arg =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
    struct UnwrapOne { using type = T; };
    template<typename T>
    struct UnwrapOne<T, true> {
        using type = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
    };

    using type = std::conditional_t<
        single_monadic_arg,
        CudaTuple<typename UnwrapOne<Args>::type...>,
        CudaTuple<Args...>>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::WHILE_BODY, Holder, Args...> {
    // WHILE_BODY returns same types as input
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::CARRY, Holder, Args...> {
    // CARRY lambda returns CudaTuple<Carried, Passthrough> - extract passthrough (second)
    using nested = typename Holder::template result_type_with_args<Context, Args...>;
    using type = std::decay_t<decltype(std::declval<nested>().template get<1>())>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::READD, Holder, Args...> {
    // READD passes through (actual concat handled by type system)
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::RECURSE, Holder, Args...> {
    // Derive output from the body's return type (matches TRANSFORM). A
    // recurse body taking N args still produces a single result tuple, so
    // downstream ops see the body's return shape — not the input arity.
    //
    // Monadic-aware: a single Maybe-arg upstream is unwrapped to value_type
    // before computing the body's return — matches the runtime unwrap in
    // task.cuh's RECURSE branch (apply_recurse_lifted). Gated on
    // lift_recurse_dispatch_v so non-monadic recurse with wrapped-arg
    // lambdas (rare but legal) stays on the raw path.
    using UnwrappedArgsTuple = typename SimpleUnwrapTuple<CudaTuple<Args...>>::type;

    // PCT-gated unwrap: value_type only accessed when T is monadic.
    template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
    struct UnwrapOne { using type = T; };
    template<typename T>
    struct UnwrapOne<T, true> {
        using type = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
    };

    template<typename Tup> struct ChooseEffectiveArgs;
    template<typename... U>
    struct ChooseEffectiveArgs<CudaTuple<U...>> {
        static constexpr bool use_monadic = Holder::template lift_recurse_dispatch_v<U...>;
        using type = std::conditional_t<
            use_monadic,
            CudaTuple<typename UnwrapOne<U>::type...>,
            CudaTuple<U...>>;
    };
    using EffectiveArgsTuple = typename ChooseEffectiveArgs<UnwrappedArgsTuple>::type;

    template<typename UnwrappedTuple>
    struct ComputeResult;

    template<typename... UnwrappedArgs>
    struct ComputeResult<CudaTuple<UnwrappedArgs...>> {
        static_assert(Holder::template is_callable_with_context<Context, UnwrappedArgs...>,
            "recurse: body functor is not callable with (Context&, args...) for the chain's args at this point");
        using raw_result = typename Holder::template result_type_with_args<Context, UnwrappedArgs...>;
        using type = typename EnsureCudaTuple<raw_result>::type;
    };

    using type = typename ComputeResult<EffectiveArgsTuple>::type;
};

// Monadic-aware: a single Maybe-arg from the parent chain is unwrapped to
// its value_type. Mirrors RECURSE — the wave/frontier kernel runs against
// the raw T (lambda takes T directly) and the downstream chain sees T.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::WAVE, Holder, Args...> {
    static constexpr bool single_monadic_arg =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
    struct UnwrapOne { using type = T; };
    template<typename T>
    struct UnwrapOne<T, true> {
        using type = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
    };

    using type = std::conditional_t<
        single_monadic_arg,
        CudaTuple<typename UnwrapOne<Args>::type...>,
        CudaTuple<Args...>>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::FRONTIER, Holder, Args...> {
    static constexpr bool single_monadic_arg =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
    struct UnwrapOne { using type = T; };
    template<typename T>
    struct UnwrapOne<T, true> {
        using type = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
    };

    using type = std::conditional_t<
        single_monadic_arg,
        CudaTuple<typename UnwrapOne<Args>::type...>,
        CudaTuple<Args...>>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::SET_TABLE_SIZE, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::SPAWN_TABLE_INIT, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::INIT_AGGREGATE_TABLE, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::AGGREGATE_BY_KEY, Holder, Args...> {
    using result_type = typename Holder::template result_type_with_args<Context, Args...>;
    
    template<typename T> struct ExtractKeyValue;
    template<typename K, typename V>
    struct ExtractKeyValue<CudaTuple<K, V>> { using key_type = K; using value_type = V; };
    
    using kv = ExtractKeyValue<result_type>;
    using table_type = typename AggregateByKeyMetadata<typename kv::key_type, typename kv::value_type>::table_type;
    using type = CudaTuple<table_type*>;
};

// Whole-group primitives (scan / sort / reduce_by_key): same output types as
// ComputeHolderOutput (flow_types.cuh). Without these the trace failed with an
// incomplete type for any flow in which one of them follows another group.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::SCAN, Holder, Args...> {
    using type = typename ComputeHolderOutput<Holder, Context, Args...>::type;
};
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::SORT, Holder, Args...> {
    using type = typename ComputeHolderOutput<Holder, Context, Args...>::type;
};
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::REDUCE_BY_KEY, Holder, Args...> {
    using type = typename ComputeHolderOutput<Holder, Context, Args...>::type;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResult {
    using type = typename ComputeIntermediateResultImpl<Context, Holder::operation, Holder, Args...>::type;
};

// One TraceFlowTypes step for a single holder (same per-holder logic as the
// legacy recursion below); the chain is walked by lc::chunked_fold_t.
template<typename Context, typename... Args>
struct TFTState { using context = Context; using result = CudaTuple<Args...>; };

// Context a TFTStep hands to the next holder: a DummyContext carrying only the
// carried type. It lives at namespace scope, keyed on that type alone. A member
// class of TFTStep (the legacy NextContext) has the enclosing
// TFTStep<TFTState<Context, ...>, Holder> -- i.e. the previous context -- in its
// identity, so the context type nests once per holder, and each level reaches the
// previous one twice (enclosing class + ctx_carried's alias sugar). cudafe++'s
// code generator checks every emitted typedef (e.g. safe_invoke_result's
// decltype(f(ctx, args...)) per transform x context) with an unmemoized
// type-tree walk (target_type_has_circularity), which expands that DAG as a
// tree: 34 s -> 394 s of cudafe++ from 19 to 20 for_each/transform/close
// stages, >25 min at 24.
template<typename Carried>
struct TFTCarryContext : DummyContext { using carried_type = Carried; };

template<typename State, typename Holder>
struct TFTStep;

template<typename Context, typename... Args, typename FirstHolder>
struct TFTStep<TFTState<Context, Args...>, FirstHolder> {
    static constexpr bool is_carry = FirstHolder::operation == operator_type::CARRY;
    static constexpr bool is_readd = FirstHolder::operation == operator_type::READD;
    template<typename C, typename = void>
    struct GetContextCarried { using type = CudaTuple<>; };
    template<typename C>
    struct GetContextCarried<C, std::void_t<typename C::carried_type>> { using type = typename C::carried_type; };
    using ctx_carried = typename GetContextCarried<std::remove_reference_t<Context>>::type;
    template<typename H, typename = void>
    struct CarryExtract { using type = ctx_carried; };
    template<typename H>
    struct CarryExtract<H, std::enable_if_t<H::operation == operator_type::CARRY>> {
        using nested = typename H::template result_type_with_args<std::remove_reference_t<Context>, Args...>;
        using type = std::decay_t<decltype(std::declval<nested>().template get<0>())>;
    };
    using next_carried = std::conditional_t<is_carry, typename CarryExtract<FirstHolder>::type,
                         std::conditional_t<is_readd, CudaTuple<>, ctx_carried>>;
    using NextContext = TFTCarryContext<next_carried>;
    using NormalResult = typename ComputeIntermediateResult<std::remove_reference_t<Context>, FirstHolder, Args...>::type;
    using ReaddResult = typename ConcatTuples<CudaTuple<Args...>, ctx_carried>::type;
    using IntermediateResult = std::conditional_t<is_readd, ReaddResult, NormalResult>;
    template<typename T> struct to_state;
    template<typename... Ns> struct to_state<CudaTuple<Ns...>> { using type = TFTState<NextContext, Ns...>; };
    using type = typename to_state<IntermediateResult>::type;
};

template<typename Context, typename FlowType, typename... Args>
struct TraceFlowTypesLegacy;
template<typename Context, typename ExecutorType, typename... Args>
struct TraceFlowTypesLegacy<Context, flow<ExecutorType>, Args...> { using type = CudaTuple<Args...>; };
template<typename Context, typename FlowType, typename ArgsTuple>
struct TraceFlowTypesLegacyHelper;
template<typename Context, typename FlowType, typename... A>
struct TraceFlowTypesLegacyHelper<Context, FlowType, std::tuple<A...>> {
    using type = typename TraceFlowTypesLegacy<Context, FlowType, A...>::type;
};

template<typename Context, typename ExecutorType, typename FirstHolder, typename... RestHolders, typename... Args>
struct TraceFlowTypes<Context, flow<ExecutorType, FirstHolder, RestHolders...>, Args...> {
    using type = typename lc::chunked_fold_t<TFTStep, TFTState<Context, Args...>, FirstHolder, RestHolders...>::result;
#ifdef ANDES_LONGCHAIN_EQUIV_CHECK
    static_assert(std::is_same_v<type, typename TraceFlowTypesLegacy<Context, flow<ExecutorType, FirstHolder, RestHolders...>, Args...>::type>,
                  "TraceFlowTypes mismatch");
#endif
};

template<typename Context, typename ExecutorType, typename FirstHolder, typename... RestHolders, typename... Args>
struct TraceFlowTypesLegacy<Context, flow<ExecutorType, FirstHolder, RestHolders...>, Args...> {
    // All helper members are public on purpose. They USED to be `private:`
    // for hygiene, but with NVCC 12.8 that triggered a two-phase-lookup
    // bug: if a TU first instantiates a flow that pulls TraceFlowTypes
    // through its public `type` alias, and then later references one of
    // the inner types (e.g. by mentioning the same CudaTuple<...>
    // specialisation at namespace scope), the access check is re-run in
    // external context and `NextContext` was no longer accessible —
    // producing a `private within this context` error that surfaced at
    // the *user's* later reference even though their code didn't touch
    // NextContext. See andes/correctness_tests bug11 commit notes and
    // debug/cudatuple_static_assert_repro.cu for the minimal triage.
    static constexpr bool is_carry = FirstHolder::operation == operator_type::CARRY;
    static constexpr bool is_readd = FirstHolder::operation == operator_type::READD;

    // Safe access to Context::carried_type (defaults to CudaTuple<> if missing)
    template<typename C, typename = void>
    struct GetContextCarried { using type = CudaTuple<>; };
    template<typename C>
    struct GetContextCarried<C, std::void_t<typename C::carried_type>> { using type = typename C::carried_type; };
    using ctx_carried = typename GetContextCarried<std::remove_reference_t<Context>>::type;

    // For CARRY: extract carried type (first element of nested result)
    template<typename H, typename = void>
    struct CarryExtract { using type = ctx_carried; };

    template<typename H>
    struct CarryExtract<H, std::enable_if_t<H::operation == operator_type::CARRY>> {
        using nested = typename H::template result_type_with_args<std::remove_reference_t<Context>, Args...>;
        using type = std::decay_t<decltype(std::declval<nested>().template get<0>())>;
    };

    using next_carried = std::conditional_t<is_carry, typename CarryExtract<FirstHolder>::type,
                         std::conditional_t<is_readd, CudaTuple<>, ctx_carried>>;

    // Lightweight context wrapper that just carries the carried_type
    struct NextContext : DummyContext {
        using carried_type = next_carried;
    };

    // For READD: concat current args with carried
    using NormalResult = typename ComputeIntermediateResult<std::remove_reference_t<Context>, FirstHolder, Args...>::type;
    using ReaddResult = typename ConcatTuples<CudaTuple<Args...>, ctx_carried>::type;
    using IntermediateResult = std::conditional_t<is_readd, ReaddResult, NormalResult>;

    using NextArgsTuple = typename ExtractCudaTupleTypes<IntermediateResult>::tuple_type;

    using type = typename TraceFlowTypesLegacyHelper<NextContext, flow<ExecutorType, RestHolders...>, NextArgsTuple>::type;
};

// Helper to unpack std::tuple into Args...
template<typename Context, typename FlowType, typename ArgsTuple>
struct TraceFlowTypesHelper;

template<typename Context, typename FlowType, typename... Args>
struct TraceFlowTypesHelper<Context, FlowType, std::tuple<Args...>> {
    using type = typename TraceFlowTypes<Context, FlowType, Args...>::type;
};

// Convenience alias for tracing with tuple of input types
template<typename Context, typename FlowType, typename ArgsTuple>
using TraceFlowTypesWithTuple = TraceFlowTypesHelper<Context, FlowType, ArgsTuple>;

// Seed task of an inline-safe first group: it is created, run inline and dropped
// inside one submit_with_future_kernel, so it can live in a reusable per-type
// device buffer instead of a Gallatin malloc + free (ANDES_SEED_IN_PLACE). A busy
// flag covers overlapping submits (e.g. per-thread default streams): the loser
// takes the heap path.
#ifndef ANDES_SEED_IN_PLACE
#define ANDES_SEED_IN_PLACE 1
#endif
template<typename TaskPathType, typename InitialArgsTuple, typename ArgPackType> struct SeedTaskType;
template<typename TaskPathType, typename InitialArgsTuple, typename... Ts>
struct SeedTaskType<TaskPathType, InitialArgsTuple, ArgPack<Ts...>> {
    // exactly what createNextTaskInPlace<0, InitialArgsTuple>(..., DIMS<1>, ...) constructs
    using type = typename TaskPathType::template InPlaceTaskType<0, InitialArgsTuple, 1, Ts...>::type;
};
// Keyed by size (rounded to 64 B), NOT by task type: the host-side registration
// stub of a __device__ variable template must name its template arguments, and a
// FlowTask type can contain extended-lambda closure types it cannot name. Flows
// whose seed tasks round to the same size share one buffer (busy flag).
template<size_t Bytes> struct alignas(64) SeedTaskStorage { unsigned char bytes[Bytes]; };
template<size_t Bytes> __device__ SeedTaskStorage<Bytes> andes_seed_task_buf;
template<size_t Bytes> __device__ unsigned int andes_seed_task_busy = 0u;
template<typename T> constexpr size_t seed_task_bytes() { return (sizeof(T) + 63) & ~size_t(63); }

// Body of the seed (submit) kernel: build the seed task and run / queue Group 0.
template<typename TaskPathType, typename ExecutorType, typename ArgPackType, typename FutureType>
__device__ __forceinline__ void submit_seed_body(
    TaskPathType* task_path,
    ExecutorType* executor,
    ArgPackType initial_args,
    FutureType* future
) {
    // Extract initial args types as CudaTuple, unwrapping DeviceFuture pointers
    using RawArgsTuple = typename ArgPackType::as_tuple_type;
    using InitialArgsTuple = typename UnwrapFutureTypes<RawArgsTuple>::type;

    constexpr bool seed_inline = TaskPathType::first_group_inline_safe ||
        (TaskPathType::seed_inline_wave_safe && !::andes::cuda_tuple_first_is_monadic_v<InitialArgsTuple>);

    // Thread 0 builds the seed task; all block threads then cooperate to run
    // Group 0 inline. This kernel is launched <<<1, N>>> where N ==
    // first_group_block_size when the first group is inline-safe (else 1).
    __shared__ GpuTaskBase* s_first_task;
    __shared__ unsigned int s_seed_in_place;
    if (threadIdx.x == 0) {
        task_path->set_executor(executor, 2);

        // The user future starts at (ready=false, was_skipped=false) from the
        // host-side cudaMemset in SubmissionHandle's ctor. We deliberately do
        // not pre-seed any state here — that would either make downstream
        // consumers (chained submits, in-flow continuations) see a stale
        // resolution, or make get() return the wrong thing before
        // launch_tasks runs. Instead, the "no task ever writes" case is
        // handled by ActiveHandleManager::finalize_all() at the end of
        // Executor::launch_tasks: it sets was_skipped=true on any future the
        // kernel left at !ready, only after the kernel has had its chance.
        GpuTaskBase* seed = nullptr;
        s_seed_in_place = 0u;
#if ANDES_SEED_IN_PLACE
        if constexpr (seed_inline) {
            using seed_t = typename SeedTaskType<TaskPathType, InitialArgsTuple, ArgPackType>::type;
            if (atomicCAS(&andes_seed_task_busy<seed_task_bytes<seed_t>()>, 0u, 1u) == 0u) {
                seed = task_path->template createNextTaskInPlace<0, InitialArgsTuple>(
                    (void*)andes_seed_task_buf<seed_task_bytes<seed_t>()>.bytes, initial_args, DIMS<1>(1), nullptr, (void*)future, nullptr, nullptr, true);
                s_seed_in_place = 1u;
            }
        }
#endif
        if (seed == nullptr)
            seed = task_path->template createNextTask<0, InitialArgsTuple>(initial_args, DIMS<1>(1), nullptr, (void*)future, nullptr, nullptr, true);
        s_first_task = seed;
        ANDES_CTRL_STAMP(2);
    }
    __syncthreads();

    GpuTaskBase* first_task = s_first_task;
    if (first_task == nullptr) return;

    if constexpr (seed_inline) {
        // Group 0 is a setup prefix ending in for_each (setup transforms/filters
        // + metadata + the for_each spawn) — run it inline here instead of
        // paying a full executor round. Run it across all block_size threads
        // (block_id = threadIdx.x, one logical task), exactly as
        // process_tasks_kernel dispatches a single task; the for_each handler
        // then submits Group 1 (the parallel work) directly.
        //
        // Readiness gate: an unresolved DeviceFuture input would be
        // dereferenced by an inline run, so defer instead. ready() reads shared
        // future state, so it is uniform across the block.
        if (first_task->ready()) {
            // first_group_inline_safe guarantees no Group 0 holder calls
            // ctx.allocate(), so a null-sentinel smem_allocator (no backing
            // storage) suffices — matching the analogous inline path in
            // task_path.cuh. We must NOT build the offset-based smem_allocator
            // over a *static* __shared__ array here: it stores a byte offset
            // relative to the kernel's dynamic `extern __shared__` region and
            // re-derives the base from that declaration, so a static array's
            // offset is garbage and the header write lands out of bounds
            // (observed as an illegal global write at submit time). An
            // unexpected ctx.allocate() trips the null assertion.
            smem_allocator inline_alloc(smem_allocator_null);
            first_task->run(inline_alloc, 2, /*logical_tid=*/0, /*block_id=*/threadIdx.x);
            __syncthreads();
            if (threadIdx.x == 0) {
                ANDES_CTRL_STAMP(3);
#if ANDES_SEED_IN_PLACE
                if (s_seed_in_place) {
                    using seed_t = typename SeedTaskType<TaskPathType, InitialArgsTuple, ArgPackType>::type;
                    __threadfence();
                    atomicExch(&andes_seed_task_busy<seed_task_bytes<seed_t>()>, 0u);   // buffer free for the next submit
                } else
#endif
                andes::global_free(first_task);
                ANDES_CTRL_STAMP(4);
            }
        } else if (threadIdx.x == 0) {
#if ANDES_SEED_IN_PLACE
            if (s_seed_in_place) {
                // Parked for the holder-queue drain: it outlives this kernel, so
                // rebuild it on the heap and hand the buffer back.
                using seed_t = typename SeedTaskType<TaskPathType, InitialArgsTuple, ArgPackType>::type;
                first_task = task_path->template createNextTask<0, InitialArgsTuple>(initial_args, DIMS<1>(1), nullptr, (void*)future, nullptr, nullptr, true);
                __threadfence();
                atomicExch(&andes_seed_task_busy<seed_task_bytes<seed_t>()>, 0u);
            }
#endif
            executor->defer(first_task);
        }
    } else if (threadIdx.x == 0) {
        if (first_task->ready()) {
            executor->submit(first_task, 2);
        } else {
            executor->defer(first_task);
        }
    }
}

// Kernel to submit initial task with future. run_mode (ANDES_LAZY_SEED, see
// utils/lazy_seed.cuh): 0 = plain seed; 1/2 = the last seed of a launch_tasks(),
// which drives the run itself (2: earlier seeds ran, so the controller must start).
template<typename TaskPathType, typename ExecutorType, typename ArgPackType, typename FutureType>
__global__ void submit_with_future_kernel(
    TaskPathType* task_path,
    ExecutorType* executor,
    ArgPackType initial_args,
    FutureType* future,
    unsigned int run_mode
) {
    ANDES_FPROF_SUBMIT_SPAN();
    if (threadIdx.x == 0) ANDES_CTRL_STAMP(0);
    // PDL (utils/pdl.cuh): let a programmatically-launched dependent (the next
    // seed, or the round-0 controller) start launching now -- it still waits for
    // this kernel's completion -- and, if this seed was itself launched that way,
    // wait for the previous seed before touching any state.
    // A run-mode seed is the last launch before wait() and tail-launches the
    // controller itself: it must NOT trigger dependents -- that tail-launched round 0
    // would then wait (griddepcontrol.wait) on this very grid, which cannot complete
    // before its tail launch does.
#ifndef ANDES_LAZY_TRIGGER_ALWAYS
    if (run_mode == 0u)
#endif
        ANDES_PDL_TRIGGER();
    ANDES_PDL_WAIT();
    if (threadIdx.x == 0) ANDES_CTRL_STAMP(1);
    if (threadIdx.x == 0) ANDES_DBG_EV(6, run_mode);
#if ANDES_LAZY_SEED
    if (run_mode) {
        if (threadIdx.x == 0) executor->seed_run_begin();
        __syncthreads();
    }
#endif
    submit_seed_body<TaskPathType, ExecutorType, ArgPackType, FutureType>(task_path, executor, initial_args, future);
#if ANDES_LAZY_SEED
    if (run_mode) {
        __syncthreads();
        if (threadIdx.x == 0) executor->seed_run_end(run_mode == 2u);
    }
#else
    (void)run_mode;
#endif
}

/// Launch a seed kernel (programmatically dependent on a preceding seed, see utils/pdl.cuh).
template<typename TP, typename EX, typename AP, typename FT>
inline void launch_seed_kernel(TP* task_path, EX* executor, AP initial_args, FT* future, uint32_t threads) {
#if ANDES_LAZY_SEED
    // Deferred to launch_tasks() (utils/lazy_seed.cuh); the args are captured by value.
    lazy_seed::pending(executor).push_back([=](unsigned int mode) {
        pdl::launch(submit_with_future_kernel<TP, EX, AP, FT>, dim3(1), dim3(threads), task_path, executor, initial_args, future, mode);
        pdl::last_launch_was_seed() = (mode == 0u);   // a run-mode seed launches children: no PDL after it
    });
#else
    pdl::launch(submit_with_future_kernel<TP, EX, AP, FT>, dim3(1), dim3(threads), task_path, executor, initial_args, future, 0u);
    pdl::last_launch_was_seed() = true;
#endif
}

// ---------------------------------------------------------------------------
// Shared print() helpers used by both FinalizedFlowWithResult and
// FinalizedFlow. Pulled out of those classes (which had identical 70-line
// copies of these) into free templates so the two paths can't drift.
// ---------------------------------------------------------------------------
namespace flow_print_detail {

template<size_t Idx, typename Tuple>
struct TupleTypeAt;

template<size_t Idx, typename... Ts>
struct TupleTypeAt<Idx, CudaTuple<Ts...>> {
    using type = typename TypeAt<Idx, Ts...>::type;
};

template<size_t Idx, typename Tuple>
using TupleTypeAt_t = typename TupleTypeAt<Idx, Tuple>::type;

// Subflow holders are rendered with extra indentation. We don't recurse
// further than one subflow level — the structure print is for at-a-glance
// shape inspection, not a full dump.
template<size_t HolderIdx, typename Holder>
inline void print_subflow_holder() {
    printf("          [%lu] %s (BlockSize=%u)\n",
           HolderIdx, operator_type_to_string(Holder::operation),
           Holder::block_size);
}

template<typename Group, size_t... Is>
inline void print_subflow_holders(std::index_sequence<Is...>) {
    (print_subflow_holder<Is, TupleTypeAt_t<Is, Group>>(), ...);
}

template<size_t GroupIdx, typename Group>
inline void print_subflow_group() {
    printf("        Group %lu:\n", GroupIdx);
    print_subflow_holders<Group>(std::make_index_sequence<Group::size()>{});
}

template<typename SubFusedGroups, size_t... Is>
inline void print_subflow_groups(std::index_sequence<Is...>) {
    (print_subflow_group<Is, TupleTypeAt_t<Is, SubFusedGroups>>(), ...);
}

template<typename ExecutorType, size_t HolderIdx, typename Holder>
inline void print_holder() {
    printf("  [%lu] %s", HolderIdx, operator_type_to_string(Holder::operation));

    if constexpr (Holder::operation == operator_type::SUBFLOW) {
        printf(" (BlockSize=%u, Fusable=%s)\n",
               Holder::block_size,
               Holder::fusable ? "true" : "false");

        // Print nested subflow structure (one level deep).
        if constexpr (requires { typename Holder::SubFlowType_t; }) {
            using SubFlowType = typename Holder::SubFlowType_t;
            using SubTaskPathType = TaskPath<SubFlowType, ExecutorType>;
            using SubFusedGroups = typename SubTaskPathType::fused_groups_type;
            printf("      Subflow (%lu groups):\n", (size_t)SubTaskPathType::task_count);
            print_subflow_groups<SubFusedGroups>(std::make_index_sequence<SubFusedGroups::size()>{});
        }
    } else if constexpr (Holder::operation == operator_type::BUILD_METADATA) {
        if constexpr (requires { Holder::guaranteed_first; }) {
            printf(" (GuaranteedFirst=%s)\n", Holder::guaranteed_first ? "true" : "false");
        } else {
            printf("\n");
        }
    } else {
        printf(" (BlockSize=%u, Fusable=%s)\n",
               Holder::block_size,
               Holder::fusable ? "true" : "false");
    }
}

template<typename ExecutorType, typename Group, size_t... Is>
inline void print_holders_in_group(std::index_sequence<Is...>) {
    (print_holder<ExecutorType, Is, TupleTypeAt_t<Is, Group>>(), ...);
}

template<typename ExecutorType, size_t GroupIdx, typename Group>
inline void print_group() {
    printf("Group %lu:\n", GroupIdx);
    print_holders_in_group<ExecutorType, Group>(std::make_index_sequence<Group::size()>{});
    printf("\n");
}

template<typename ExecutorType, typename FusedGroups, size_t... Is>
inline void print_fused_groups(std::index_sequence<Is...>) {
    (print_group<ExecutorType, Is, TupleTypeAt_t<Is, FusedGroups>>(), ...);
}

// Top-level entry point. `header` distinguishes the two callers
// ("Finalized Flow Structure" vs "... (With Result)").
template<typename ExecutorType, typename FusedGroups>
inline void print_flow_structure(const char* header, size_t total_groups) {
    printf("=== %s ===\n", header);
    printf("Total fused groups: %lu\n\n", total_groups);
    print_fused_groups<ExecutorType, FusedGroups>(std::make_index_sequence<FusedGroups::size()>{});
}

}  // namespace flow_print_detail

// Host-side wrapper that manages device TaskPath with futures
// Result types are deduced at submit() time based on input arguments
// DeclaredSmem default is declared on the forward decl in flow.cuh (once).
template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem>
class FinalizedFlowWithResult {
    FlowType flow;
    ExecutorType* executor;
    TaskPath<FlowType, ExecutorType>* d_task_path;

public:
    using flow_type = FlowType;
    using executor_type = ExecutorType;
    // DeclaredSmem (from `.smem<N>()`) rides into TaskPath so the typed-kernel
    // launch can size its dynamic-smem reservation; flow_smem_unset = default.
    using task_path_type = TaskPath<FlowType, ExecutorType, DeclaredSmem>;
    using fused_groups_type = typename task_path_type::fused_groups_type;
    
    // The device TaskPath is built once here (outside any timed region) and
    // reused by every submit, like FinalizedFlow's. It is immutable after
    // construction (per-submission state — args, output future — travels with
    // the submit kernel), so concurrent submissions before one launch_tasks()
    // share it safely. Host-built TaskPaths are not in the framework registry,
    // so a later finalize()'s drain cannot free it.
    FinalizedFlowWithResult(FlowType f, ExecutorType* exec)
        : flow(f), executor(exec),
          d_task_path(TaskPath<FlowType, ExecutorType>::copy_to_device(flow)) {}

    /// Wrap this finalized flow with a cudaEvent timer. The returned object
    /// has its own `.submit(...)` that records the start event, delegates to
    /// the underlying submit, and returns a TimedSubmissionHandle whose first
    /// `.get()` records the stop event and computes elapsed time. Pass a
    /// non-null `name` to print "[andes timer] <name>: <ms> ms" automatically.
    auto with_timer(const char* name = nullptr) {
        return TimedFinalizedFlow<FinalizedFlowWithResult>{*this, name};
    }

    // Create device TaskPath for this flow (Step 3)
    // Returns transformed TaskPath type (with subflows replaced by TaskPath pointers)
    __host__ auto create_device_taskpath() {
        return task_path_type::copy_to_device(flow);
    }

    // The TaskPath built at construction (reused by every submit).
    __host__ TaskPath<FlowType, ExecutorType>* device_taskpath() const { return d_task_path; }

    /// Attach a stop scope (utils/stop_token.cuh) to this flow. Its frontier,
    /// wave and recurse operators stop early once the scope (or an enclosing
    /// one) is stopped or past its deadline; the subflows it launches inherit
    /// it. Pass stop_token{} to detach. Ordered on the default stream, so it
    /// applies to every later submit().
    __host__ void set_stop_token(stop_token tok) {
        set_task_path_stop_kernel<<<1, 1>>>(d_task_path, tok.state);
    }
    __host__ void set_stop_token(const stop_source& src) { set_stop_token(src.token()); }
    
    // Submit with future for result retrieval - deduces result types from actual arguments
    template<typename... Args>
    auto submit(Args&&... args) {
#ifdef ANDES_STATS
        andes::stats_detail::register_flow_groups_for_stats<FlowType, ExecutorType>();
#endif
        // Convert SubmissionHandle arguments to their result types (as tuples)
        using UnwrappedTypes = std::tuple<typename UnwrapSubmissionHandle<std::decay_t<Args>>::type...>;
        
        // Flatten nested tuples to get individual argument types
        using InputTypes = typename FlattenTuple<typename UnwrapSubmissionHandle<std::decay_t<Args>>::type...>::type;
        
        // Apply metadata injection to get the actual flow that will execute
        using flow_chain_type = decltype(flow.to_chain());
        using injected_chain_type = typename ApplyMetadataInjectionToTuple<flow_chain_type>::type;
        
        // Convert injected chain back to flow type for tracing
        using InjectedFlowType = typename ConvertTupleToFlow<ExecutorType, injected_chain_type>::type;
        
        // Get context type from TaskPath (use void as placeholder for FlowTaskType)
        using TaskPathType = TaskPath<InjectedFlowType, ExecutorType>;
        using ContextType = typename TaskPathType::template TaskPathContext<void>;
        
        // Trace through injected flow with flattened argument types
        using FinalResultType = typename TraceFlowTypesWithTuple<ContextType, InjectedFlowType, InputTypes>::type;
        
        // Extract result types from CudaTuple
        return submit_with_result_type<FinalResultType>(std::forward<Args>(args)...);
    }
    
private:
    template<typename... ResultTypes, typename... Args>
    auto submit_with_result_type_impl(Args&&... args) {
        ANDES_FPROF_SUBMIT();
        // Store input handles in singleton to keep their device futures alive
        (store_if_handle(args), ...);

        // Device TaskPath built once at finalize() (see constructor).
        using FinalTaskPathType = TaskPath<FlowType, ExecutorType>;
        FinalTaskPathType* d_final_path = d_task_path;

        // Create handle for output
        SubmissionHandle<ResultTypes...> handle;

        // Also register the output handle so launch_tasks's finalize_all
        // pass sees it. If the kernel never writes this future (e.g. every
        // path got filtered before reaching the terminal), finalize_all
        // marks was_skipped=true. The handle returned to the caller stays
        // alive via the caller's shared_ptr; the singleton entry is just to
        // get a polymorphic SubmissionHandleBase* for finalize_all to walk.
        ActiveHandleManager::instance().add(std::make_shared<SubmissionHandle<ResultTypes...>>(handle));

        // Convert SubmissionHandles to DeviceFuture pointers for kernel
        auto initial_args = make_arg_pack(convert_arg_to_device(std::forward<Args>(args))...);

        // Launch with the first group's block_size threads when it can run
        // inline, so a block>1 Group 0 (e.g. .transform().block<256>()
        // .for_each().block<256>()...) runs cooperatively; otherwise one thread.
        static_assert(!FinalTaskPathType::first_group_inline_safe ||
                      FinalTaskPathType::first_group_block_uniform,
            "inline launch runs every Group-0 holder at first_group_block_size; "
            "an inline-safe first group must be block-uniform");
        constexpr uint32_t kInlineThreads =
            (FinalTaskPathType::first_group_inline_safe || FinalTaskPathType::seed_inline_wave_safe)
                ? FinalTaskPathType::first_group_block_size : 1u;
        launch_seed_kernel(d_final_path, executor, initial_args, handle.get_device_future(), kInlineThreads);
        // No cudaDeviceSynchronize: like FinalizedFlow::submit, the seed kernel
        // and launch_tasks()' controller are ordered on the default stream, and
        // reading the result (handle.get()) synchronizes on its own.

        return handle;
    }

private:
    // Helper to store handles in singleton
    template<typename T>
    void store_if_handle(T&& arg) {
        if constexpr (is_submission_handle<std::decay_t<T>>::value) {
            ActiveHandleManager::instance().add(std::make_shared<std::decay_t<T>>(arg));
        }
    }

public:
    
    // Device-side execution - directly execute the task chain
    template<typename ArgPack, typename Context>
    __device__ auto execute_on_device(ArgPack args, Context& ctx) {
        // Get the task path and holder chain types
        using flow_chain_type = decltype(flow.to_chain());
        using injected_chain_type = typename ApplyMetadataInjectionToTuple<flow_chain_type>::type;
        using InjectedFlowType = typename ConvertTupleToFlow<ExecutorType, injected_chain_type>::type;
        using TaskPathType = TaskPath<InjectedFlowType, ExecutorType>;
        using HolderChainType = typename TaskPathType::holder_chain_type;
        
        // Create a task and execute its chain
        FlowTask<TaskPathType, 0, HolderChainType, 1, 1, ArgPack> task(flow.task_path, HolderChainType{});
        return task.template execute_chain<0>(args, ctx);
    }
    
    template<typename ResultType, typename... Args, size_t... Is>
    auto submit_with_result_type_helper(std::index_sequence<Is...>, Args&&... args) {
        using ResultTuple = typename ExtractCudaTupleTypes<ResultType>::tuple_type;
        return submit_with_result_type_impl<std::tuple_element_t<Is, ResultTuple>...>(std::forward<Args>(args)...);
    }
    
    template<typename ResultType, typename... Args>
    auto submit_with_result_type(Args&&... args) {
        // Extract types from CudaTuple<T...> to std::tuple<T...>
        using ResultTuple = typename ExtractCudaTupleTypes<ResultType>::tuple_type;
        constexpr size_t N = std::tuple_size_v<ResultTuple>;
        return submit_with_result_type_helper<ResultType, Args...>(std::make_index_sequence<N>{}, std::forward<Args>(args)...);
    }
    
    // Print the flow structure with fusion information.
    void print() const {
        flow_print_detail::print_flow_structure<ExecutorType, fused_groups_type>(
            "Finalized Flow Structure (With Result)",
            (size_t)task_path_type::task_count);
    }

    // JIT autotune sweep — drop-in replacement for .submit() that, instead of
    // running the AOT-compiled flow once, JIT-compiles one variant per power-
    // of-2 block size within the tunable holder's declared `.block_range<>()`
    // and returns the winner's result.
    //
    // User contract is just the flow declaration:
    //   - add `.block_range<MIN, MAX>()` to whichever ops should be tuned
    //   - call `auto r = f.submit_autotune(args...)` (return type follows
    //     `.submit(args...).get()`)
    //
    // Build system must -D ANDES_AUTOTUNE_USER_SOURCE, ANDES_AUTOTUNE_INCLUDES,
    // and ANDES_AUTOTUNE_ARCH on the AOT compile (Phase 4 will auto-inject
    // these via the CMake INTERFACE target).
    // Mode-dispatching entry. The opts overload lets the user pass
    // `andes::AutotuneOpts{.warmup=2, .timed=5}` (or any subset) at call
    // time; otherwise env vars / hardcoded defaults take over.
    template<typename... Args>
    auto submit_autotune(Args&&... args) {
        return submit_autotune(andes::AutotuneOpts{}, std::forward<Args>(args)...);
    }
    template<typename... Args>
    auto submit_autotune(andes::AutotuneOpts opts, Args&&... args) {
        const char* mode = std::getenv("ANDES_AUTOTUNE_MODE");
        if (mode && std::string(mode) == "linear") {
            return submit_autotune_linear(opts, std::forward<Args>(args)...);
        }
        return submit_autotune_full(opts, std::forward<Args>(args)...);
    }

    template<typename... Args>
    auto submit_autotune_full(Args&&... args) {
        return submit_autotune_full(andes::AutotuneOpts{}, std::forward<Args>(args)...);
    }
    template<typename... Args>
    auto submit_autotune_full(andes::AutotuneOpts opts, Args&&... args) {
        using HandleT = decltype(std::declval<FinalizedFlowWithResult&>().submit(std::forward<Args>(args)...));
        using ResultT = decltype(std::declval<HandleT&>().get());
#ifdef ANDES_AUTOTUNE
        std::tuple<std::decay_t<Args>...> pack{std::forward<Args>(args)...};
        ResultT baseline = std::apply([this](auto&... a) {
            auto h = this->submit(a...);
            this->executor->launch_tasks();
            return static_cast<ResultT>(h.get());
        }, pack);
        return andes::autotune_detail::run_sweep_auto<ResultT, std::decay_t<Args>...>(
            flow, executor, opts, pack, &baseline);
#else
        (void)opts;
        auto h = submit(std::forward<Args>(args)...);
        return static_cast<ResultT>(h.get());
#endif
    }

    // Coordinate-descent autotune: sweeps each lead independently in chain
    // order, locking before moving to the next. Per-step probes truncate
    // the flow right after the lead being measured (`.finalize()`), so the
    // measurement reflects only the work up to that point. Final result is
    // produced by ONE full-flow run with the winning combo.
    template<typename... Args>
    auto submit_autotune_linear(Args&&... args) {
        return submit_autotune_linear(andes::AutotuneOpts{}, std::forward<Args>(args)...);
    }
    template<typename... Args>
    auto submit_autotune_linear(andes::AutotuneOpts opts, Args&&... args) {
        using HandleT = decltype(std::declval<FinalizedFlowWithResult&>().submit(std::forward<Args>(args)...));
        using ResultT = decltype(std::declval<HandleT&>().get());
#ifdef ANDES_AUTOTUNE
        std::tuple<std::decay_t<Args>...> pack{std::forward<Args>(args)...};
        ResultT baseline = std::apply([this](auto&... a) {
            auto h = this->submit(a...);
            this->executor->launch_tasks();
            return static_cast<ResultT>(h.get());
        }, pack);
        return andes::autotune_detail::run_sweep_linear<ResultT, std::decay_t<Args>...>(
            flow, executor, opts, pack, &baseline);
#else
        (void)opts;
        auto h = submit(std::forward<Args>(args)...);
        return static_cast<ResultT>(h.get());
#endif
    }
};

// Host-side wrapper that manages device TaskPath (no futures)
// DeclaredSmem default is declared on the forward decl in flow.cuh (once).
template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem>
class FinalizedFlow {
public:
    using executor_type = ExecutorType;
    using flow_type = FlowType;
    // DeclaredSmem (from `.smem<N>()`) rides into TaskPath so the typed-kernel
    // launch can size its dynamic-smem reservation; flow_smem_unset = default.
    using TaskPathType = TaskPath<FlowType, ExecutorType, DeclaredSmem>;
    using fused_groups_type = typename TaskPathType::fused_groups_type;
    
private:
    std::shared_ptr<TaskPathType> device_task_path;
    ExecutorType* executor;
    
public:
    FinalizedFlow(FlowType flow, ExecutorType* exec) : executor(exec) {
        TaskPathType* d_ptr = TaskPathType::copy_to_device(flow);
        device_task_path = std::shared_ptr<TaskPathType>(
            d_ptr, [](TaskPathType* ptr) { (void)ptr; }
        );
    }

    /// Attach a stop scope (utils/stop_token.cuh) to this flow; see
    /// FinalizedFlowWithResult::set_stop_token. stop_token{} detaches.
    __host__ void set_stop_token(stop_token tok) {
        set_task_path_stop_kernel<<<1, 1>>>(device_task_path.get(), tok.state);
    }
    __host__ void set_stop_token(const stop_source& src) { set_stop_token(src.token()); }

    // Submit without future (fire-and-forget)
    template<typename... Args>
    void submit(Args... args) {
        ANDES_FPROF_SUBMIT();
        (store_if_handle(args), ...);
#ifdef ANDES_STATS
        andes::stats_detail::register_flow_groups_for_stats<FlowType, ExecutorType>();
#endif
        auto initial_args = make_arg_pack(convert_arg_to_device(std::forward<Args>(args))...);
        static_assert(!TaskPathType::first_group_inline_safe ||
                      TaskPathType::first_group_block_uniform,
            "inline launch runs every Group-0 holder at first_group_block_size; "
            "an inline-safe first group must be block-uniform");
        constexpr uint32_t kInlineThreads =
            (TaskPathType::first_group_inline_safe || TaskPathType::seed_inline_wave_safe)
                ? TaskPathType::first_group_block_size : 1u;
        launch_seed_kernel(device_task_path.get(), executor, initial_args, (DeviceFuture<>*)nullptr, kInlineThreads);
        // No cudaDeviceSynchronize here: this kernel and launch_tasks'
        // executor_main_kernel both run on the default stream, so the seed
        // enqueue is ordered before the executor reads the queues, and
        // launch_tasks() syncs at the end. The sync was a redundant host↔device
        // round-trip (~15 us/call on small loads) that serialized the host on a
        // trivial seed kernel for no correctness benefit.
    }

    // Fire-and-forget autotune sweep. Same UX as the FinalizedFlowWithResult
    // version but without the baseline-result check (nothing to compare).
    template<typename... Args>
    void submit_autotune(Args&&... args) {
        submit_autotune(andes::AutotuneOpts{}, std::forward<Args>(args)...);
    }
    template<typename... Args>
    void submit_autotune(andes::AutotuneOpts opts, Args&&... args) {
#ifdef ANDES_AUTOTUNE
        std::tuple<std::decay_t<Args>...> pack{std::forward<Args>(args)...};
        andes::autotune_detail::run_sweep_auto_void<FlowType, std::decay_t<Args>...>(
            executor, opts, pack);
#else
        (void)opts;
        submit(std::forward<Args>(args)...);
#endif
    }

    /// Async submit — no sync, caller must ensure ordering
private:
    template<typename T>
    void store_if_handle(T&& arg) {
        if constexpr (is_submission_handle<std::decay_t<T>>::value) {
            ActiveHandleManager::instance().add(std::make_shared<std::decay_t<T>>(arg));
        }
    }
    
public:
    
    // Submit with future for result retrieval
    template<typename... ResultTypes, typename... Args>
    SubmissionHandle<ResultTypes...> submit_with_result(Args... args) {
        ANDES_FPROF_SUBMIT();
        SubmissionHandle<ResultTypes...> handle;
        auto initial_args = make_arg_pack(args...);
        static_assert(!TaskPathType::first_group_inline_safe ||
                      TaskPathType::first_group_block_uniform,
            "inline launch runs every Group-0 holder at first_group_block_size; "
            "an inline-safe first group must be block-uniform");
        constexpr uint32_t kInlineThreads =
            (TaskPathType::first_group_inline_safe || TaskPathType::seed_inline_wave_safe)
                ? TaskPathType::first_group_block_size : 1u;
        launch_seed_kernel(device_task_path.get(), executor, initial_args, handle.get_device_future(), kInlineThreads);
        cudaDeviceSynchronize();
        
        return handle;
    }
    
    TaskPathType* get_device_ptr() const {
        return device_task_path.get();
    }
    
    // Print the flow structure with fusion information.
    void print() const {
        flow_print_detail::print_flow_structure<ExecutorType, fused_groups_type>(
            "Finalized Flow Structure",
            (size_t)TaskPathType::task_count);
    }
};

// Helper to deduce return type from holder
template<typename Holder, typename = void>
struct DeduceHolderReturnType {
    // Default: try to use holder's result_type if it exists
    using type = typename Holder::result_type;
};

template<typename Holder>
struct DeduceHolderReturnType<Holder, std::enable_if_t<Holder::operation == operator_type::EXTRACT_REDUCER_RESULT>> {
    // EXTRACT_REDUCER_RESULT has result_type alias
    using type = typename Holder::result_type;
};
template<typename... ResultTypes>
struct DeduceHolderReturnType<lambda_holder<FinishFuture<ResultTypes...>, operator_type::TRANSFORM, true, (size_t)-1>> {
    using type = CudaTuple<ResultTypes...>;
};


} // namespace andes

#endif // andes_FINALIZED_FLOW_CUH
