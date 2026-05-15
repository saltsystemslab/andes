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

#include <memory>
#include <cuda_runtime.h>
#include <andes/core/flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/core/submission_handle.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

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
        "Your reducer must accept Context&, accumulator pointer, and value.\n"
        "\n"
        "\033[1;32mOPTION 1 - Simple API (wrap with ReducerWrapper):\033[0m\n"
        "  struct SumReducer {\n"
        "    __device__ int operator()(int* a, int b) const { return atomicAdd(a, b); }\n"
        "    __device__ static int get_default() { return 0; }\n"
        "  };\n"
        "  \n"
        "  .reduce(ReducerWrapper<SumReducer>{})  // <-- Wrap it!\n"
        "\n"
        "\033[1;32mOPTION 2 - Advanced API (direct):\033[0m\n"
        "  struct SumReducer {\n"
        "    template<typename Context>\n"
        "    __device__ int operator()(Context& ctx, int* acc, int value) const {\n"
        "      return atomicAdd(acc, value);\n"
        "    }\n"
        "    __device__ static constexpr int default_value() { return 0; }\n"
        "  };\n"
        "\n"
        "\033[1;33mCommon mistakes:\033[0m\n"
        "  \033[31m✗\033[0m Forgot to wrap simple reducer with ReducerWrapper<>\n"
        "  \033[31m✗\033[0m Missing Context& parameter as first argument\n"
        "  \033[31m✗\033[0m Accumulator should be a pointer (int* acc)\n"
        "\n"
        "================================================================================\n"
    );
    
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

// CLOSE specialization - forwards input args unchanged
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::CLOSE, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

// CLOSE_PASSTHROUGH specialization - forwards input args unchanged
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::CLOSE_PASSTHROUGH, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

// SUBFLOW specialization - trace through subflow to get result type
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::SUBFLOW, Holder, Args...> {
    using subflow_type = typename std::decay_t<Holder>::SubFlowType_t;
    using subflow_executor = typename subflow_type::executor_type;
    using subflow_chain_type = decltype(std::declval<subflow_type>().to_chain());
    using injected_subflow_chain = typename ApplyMetadataInjectionToTuple<subflow_chain_type>::type;
    using InjectedSubFlowType = typename ConvertTupleToFlow<subflow_executor, injected_subflow_chain>::type;
    
    // Recursively trace through the subflow with the current arguments
    using type = typename TraceFlowTypes<Context, InjectedSubFlowType, Args...>::type;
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
    // WHILE_CONDITION returns same types as input
    using type = CudaTuple<Args...>;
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
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::WAVE, Holder, Args...> {
    using type = CudaTuple<Args...>;
};

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResultImpl<Context, operator_type::FRONTIER, Holder, Args...> {
    using type = CudaTuple<Args...>;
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

template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResult {
    using type = typename ComputeIntermediateResultImpl<Context, Holder::operation, Holder, Args...>::type;
};

template<typename Context, typename ExecutorType, typename FirstHolder, typename... RestHolders, typename... Args>
struct TraceFlowTypes<Context, flow<ExecutorType, FirstHolder, RestHolders...>, Args...> {
private:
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
public:
    using type = typename TraceFlowTypesHelper<NextContext, flow<ExecutorType, RestHolders...>, NextArgsTuple>::type;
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

// Kernel to submit initial task with future
template<typename TaskPathType, typename ExecutorType, typename ArgPackType, typename FutureType>
__global__ void submit_with_future_kernel(
    TaskPathType* task_path, 
    ExecutorType* executor, 
    ArgPackType initial_args,
    FutureType* future
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        task_path->set_executor(executor, 2);

        // Extract initial args types as CudaTuple, unwrapping DeviceFuture pointers
        using RawArgsTuple = typename ArgPackType::as_tuple_type;
        using InitialArgsTuple = typename UnwrapFutureTypes<RawArgsTuple>::type;

        auto* first_task = task_path->template createNextTask<0, InitialArgsTuple>(initial_args, DIMS<1>(1), nullptr, (void*)future, nullptr, nullptr, true);
        if (first_task != nullptr) {
            if constexpr (TaskPathType::first_group_inline_safe) {
                // Group 0 is a 1-thread for_each — run it inline here instead of going
                // through a full kernel round.  The for_each handler will submit Group 1
                // directly to queues[2] with the correct n_threads_in_task.
                //
                // first_group_inline_safe guarantees no Group 0 holder calls
                // ctx.allocate(), so we pass a null-sentinel smem_allocator — no
                // __shared__ scratch, no header init, no __syncthreads.  Any unexpected
                // ctx.allocate() trips smem_allocator's null assertion with a pointer
                // to .may_smem_alloc() for the user.
                //
                // Mirror the non-inline branch's readiness gate: if any input arg is an
                // unresolved DeviceFuture (e.g. caller chained a SubmissionHandle from a
                // prior submission), running inline would dereference it.  Defer instead.
                if (first_task->ready()) {
                    smem_allocator null_alloc(smem_allocator_null);
                    first_task->run(null_alloc, 2, 0, 0);
                    andes::global_free(first_task);
                } else {
                    executor->defer(first_task);
                }
            } else {
                if (first_task->ready()) {
                    executor->submit(first_task, 2);
                } else {
                    executor->defer(first_task);
                }
            }
        }
    }
}

// Host-side wrapper that manages device TaskPath with futures
// Result types are deduced at submit() time based on input arguments
template<typename FlowType, typename ExecutorType>
class FinalizedFlowWithResult {
    FlowType flow;
    ExecutorType* executor;
    
public:
    using flow_type = FlowType;
    using executor_type = ExecutorType;
    using task_path_type = TaskPath<FlowType, ExecutorType>;
    using fused_groups_type = typename task_path_type::fused_groups_type;
    
    FinalizedFlowWithResult(FlowType f, ExecutorType* exec) : flow(f), executor(exec) {}
    
    // Create device TaskPath for this flow (Step 3)
    // Returns transformed TaskPath type (with subflows replaced by TaskPath pointers)
    __host__ auto create_device_taskpath() {
        return task_path_type::copy_to_device(flow);
    }
    
    // Submit with future for result retrieval - deduces result types from actual arguments
    template<typename... Args>
    auto submit(Args&&... args) {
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
        // Store input handles in singleton to keep their device futures alive
        (store_if_handle(args), ...);

        // Copy flow to device (without FinishFuture - we'll pass future directly)
        using FinalTaskPathType = TaskPath<FlowType, ExecutorType>;

#ifdef ANDES_BACKEND_GRAPH
        // Graph backend: walk the flow's holder chain and build per-template
        // FrontierDispatcher graphs before the chain is snapshot'd to device.
        // The dispatchers own host-side cudaGraphExec_t handles drained by
        // Executor::launch_tasks between executor-graph rounds.
        {
            using TmpArgPack = decltype(make_arg_pack(
                convert_arg_to_device(std::declval<Args>())...));
            using RawTuple = typename TmpArgPack::as_tuple_type;
            // InitialArgsTuple convention is CudaTuple<...> (see submit_with_future_kernel).
            using IATuple = typename UnwrapFutureTypes<RawTuple>::type;
            FrontierWalker<FlowType, FinalTaskPathType, ExecutorType,
                           IATuple>::run(flow, executor);
        }
#endif

        FinalTaskPathType* d_final_path = FinalTaskPathType::copy_to_device(flow);

        // Create handle for output
        SubmissionHandle<ResultTypes...> handle;

        // Convert SubmissionHandles to DeviceFuture pointers for kernel
        auto initial_args = make_arg_pack(convert_arg_to_device(std::forward<Args>(args))...);

        submit_with_future_kernel<<<1, 1>>>(
            d_final_path,
            executor,
            initial_args,
            handle.get_device_future()
        );
        cudaDeviceSynchronize();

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
        FlowTask<TaskPathType, 0, HolderChainType, 1, 1, 1, ArgPack> task(flow.task_path, HolderChainType{});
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
    
    // Print the flow structure with fusion information
    void print() const {
        printf("=== Finalized Flow Structure (With Result) ===\n");
        printf("Total fused groups: %lu\n\n", (size_t)task_path_type::task_count);
        print_fused_groups_impl<fused_groups_type>(std::make_index_sequence<fused_groups_type::size()>{});
    }
    
private:
    // Helper to extract type from tuple at index
    template<size_t Idx, typename Tuple>
    struct TupleTypeAt;
    
    template<size_t Idx, typename... Ts>
    struct TupleTypeAt<Idx, CudaTuple<Ts...>> {
        using type = typename TypeAt<Idx, Ts...>::type;
    };
    
    template<size_t Idx, typename Tuple>
    using TupleTypeAt_t = typename TupleTypeAt<Idx, Tuple>::type;
    
    template<typename FusedGroups, size_t... Is>
    void print_fused_groups_impl(std::index_sequence<Is...>) const {
        (print_group_impl<Is, TupleTypeAt_t<Is, FusedGroups>>(), ...);
    }
    
    template<size_t GroupIdx, typename Group>
    void print_group_impl() const {
        printf("Group %lu:\n", GroupIdx);
        print_holders_in_group_impl<Group>(std::make_index_sequence<Group::size()>{});
        printf("\n");
    }
    
    template<typename Group, size_t... Is>
    void print_holders_in_group_impl(std::index_sequence<Is...>) const {
        (print_holder_impl<Is, TupleTypeAt_t<Is, Group>>(), ...);
    }
    
    template<size_t HolderIdx, typename Holder>
    void print_holder_impl() const {
        printf("  [%lu] %s", HolderIdx, operator_type_to_string(Holder::operation));
        
        // Special handling for subflows
        if constexpr (Holder::operation == operator_type::SUBFLOW) {
            printf(" (BlockSize=%u, TileSize=%u, Fusable=%s)\n",
                   Holder::block_size, Holder::tile_size,
                   Holder::fusable ? "true" : "false");
            
            // Print nested subflow structure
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
            printf(" (BlockSize=%u, TileSize=%u, Fusable=%s)\n",
                   Holder::block_size, Holder::tile_size,
                   Holder::fusable ? "true" : "false");
        }
    }
    
    // Print subflow groups with indentation
    template<typename SubFusedGroups, size_t... Is>
    void print_subflow_groups(std::index_sequence<Is...>) const {
        (print_subflow_group<Is, TupleTypeAt_t<Is, SubFusedGroups>>(), ...);
    }
    
    template<size_t GroupIdx, typename Group>
    void print_subflow_group() const {
        printf("        Group %lu:\n", GroupIdx);
        print_subflow_holders<Group>(std::make_index_sequence<Group::size()>{});
    }
    
    template<typename Group, size_t... Is>
    void print_subflow_holders(std::index_sequence<Is...>) const {
        (print_subflow_holder<Is, TupleTypeAt_t<Is, Group>>(), ...);
    }
    
    template<size_t HolderIdx, typename Holder>
    void print_subflow_holder() const {
        printf("          [%lu] %s (BlockSize=%u, TileSize=%u)\n",
               HolderIdx, operator_type_to_string(Holder::operation),
               Holder::block_size, Holder::tile_size);
    }
};

// Host-side wrapper that manages device TaskPath (no futures)
template<typename FlowType, typename ExecutorType>
class FinalizedFlow {
public:
    using executor_type = ExecutorType;
    using flow_type = FlowType;
    using TaskPathType = TaskPath<FlowType, ExecutorType>;
    using fused_groups_type = typename TaskPathType::fused_groups_type;
    
private:
    std::shared_ptr<TaskPathType> device_task_path;
    ExecutorType* executor;
#ifdef ANDES_BACKEND_GRAPH
    FlowType host_flow_;
#endif

public:
    FinalizedFlow(FlowType flow, ExecutorType* exec) : executor(exec)
#ifdef ANDES_BACKEND_GRAPH
        , host_flow_(flow)
#endif
    {
        TaskPathType* d_ptr = TaskPathType::copy_to_device(flow);
        device_task_path = std::shared_ptr<TaskPathType>(
            d_ptr, [](TaskPathType* ptr) { (void)ptr; }
        );
    }

    // Submit without future (fire-and-forget)
    template<typename... Args>
    void submit(Args... args) {
        (store_if_handle(args), ...);

#ifdef ANDES_BACKEND_GRAPH
        // Register frontier dispatchers for this flow's holders before any
        // task can fire. The device-side TaskPath holders carry the
        // dispatcher pointer in their `graph_dispatcher` field, populated
        // by FrontierWalker. Use the flow_type's holders as the chain.
        // NB: device_task_path was already created at construction time
        // (without frontier dispatchers wired); for graph mode we need to
        // re-copy after walking. For now, walk + rebuild.
        // -- limitation: assumes single submit per FinalizedFlow.
        {
            using TmpArgPack = decltype(make_arg_pack(
                convert_arg_to_device(std::declval<Args>())...));
            using RawTuple = typename TmpArgPack::as_tuple_type;
            using IATuple = typename UnwrapFutureTypes<RawTuple>::type;
            FrontierWalker<flow_type, TaskPathType, ExecutorType,
                           IATuple>::run(host_flow_, executor);
            TaskPathType* d_ptr = TaskPathType::copy_to_device(host_flow_);
            device_task_path.reset(d_ptr, [](TaskPathType*){});
        }
#endif

        auto initial_args = make_arg_pack(convert_arg_to_device(std::forward<Args>(args))...);
        submit_with_future_kernel<<<1, 1>>>(
            device_task_path.get(),
            executor,
            initial_args,
            (DeviceFuture<>*)nullptr
        );
        cudaDeviceSynchronize();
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
        SubmissionHandle<ResultTypes...> handle;
        auto initial_args = make_arg_pack(args...);
        
        submit_with_future_kernel<<<1, 1>>>(
            device_task_path.get(), 
            executor, 
            initial_args,
            handle.get_device_future()
        );
        cudaDeviceSynchronize();
        
        return handle;
    }
    
    TaskPathType* get_device_ptr() const {
        return device_task_path.get();
    }
    
    // Print the flow structure with fusion information
    void print() const {
        printf("=== Finalized Flow Structure ===\n");
        printf("Total fused groups: %lu\n\n", (size_t)TaskPathType::task_count);
        print_fused_groups_impl<fused_groups_type>(std::make_index_sequence<fused_groups_type::size()>{});
    }
    
private:
    // Helper to extract type from tuple at index
    template<size_t Idx, typename Tuple>
    struct TupleTypeAt;
    
    template<size_t Idx, typename... Ts>
    struct TupleTypeAt<Idx, CudaTuple<Ts...>> {
        using type = typename TypeAt<Idx, Ts...>::type;
    };
    
    template<size_t Idx, typename Tuple>
    using TupleTypeAt_t = typename TupleTypeAt<Idx, Tuple>::type;
    
    template<typename FusedGroups, size_t... Is>
    void print_fused_groups_impl(std::index_sequence<Is...>) const {
        (print_group_impl<Is, TupleTypeAt_t<Is, FusedGroups>>(), ...);
    }
    
    template<size_t GroupIdx, typename Group>
    void print_group_impl() const {
        printf("Group %lu:\n", GroupIdx);
        print_holders_in_group_impl<Group>(std::make_index_sequence<Group::size()>{});
        printf("\n");
    }
    
    template<typename Group, size_t... Is>
    void print_holders_in_group_impl(std::index_sequence<Is...>) const {
        (print_holder_impl<Is, TupleTypeAt_t<Is, Group>>(), ...);
    }
    
    template<size_t HolderIdx, typename Holder>
    void print_holder_impl() const {
        printf("  [%lu] %s", HolderIdx, operator_type_to_string(Holder::operation));
        
        // Special handling for subflows
        if constexpr (Holder::operation == operator_type::SUBFLOW) {
            printf(" (BlockSize=%u, TileSize=%u, Fusable=%s)\n",
                   Holder::block_size, Holder::tile_size,
                   Holder::fusable ? "true" : "false");
            
            // Print nested subflow structure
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
            printf(" (BlockSize=%u, TileSize=%u, Fusable=%s)\n",
                   Holder::block_size, Holder::tile_size,
                   Holder::fusable ? "true" : "false");
        }
    }
    
    // Print subflow groups with indentation
    template<typename SubFusedGroups, size_t... Is>
    void print_subflow_groups(std::index_sequence<Is...>) const {
        (print_subflow_group<Is, TupleTypeAt_t<Is, SubFusedGroups>>(), ...);
    }
    
    template<size_t GroupIdx, typename Group>
    void print_subflow_group() const {
        printf("        Group %lu:\n", GroupIdx);
        print_subflow_holders<Group>(std::make_index_sequence<Group::size()>{});
    }
    
    template<typename Group, size_t... Is>
    void print_subflow_holders(std::index_sequence<Is...>) const {
        (print_subflow_holder<Is, TupleTypeAt_t<Is, Group>>(), ...);
    }
    
    template<size_t HolderIdx, typename Holder>
    void print_subflow_holder() const {
        printf("          [%lu] %s (BlockSize=%u, TileSize=%u)\n",
               HolderIdx, operator_type_to_string(Holder::operation),
               Holder::block_size, Holder::tile_size);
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
