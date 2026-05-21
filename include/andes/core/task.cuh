/**
 * @file task.cuh
 * @brief GPU task implementation for flow execution
 * 
 * Implements FlowTask which executes fused operation chains on GPU.
 * Handles operation dispatch, metadata management, and result propagation.
 */

#ifndef andes_TASK_CUH
#include <andes/utils/andes_assert.cuh>
#define andes_TASK_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cooperative_groups.h>
#include <andes/utils/andes_stats.cuh>
#include <andes/core/task_base.cuh>
#include <andes/core/submission_handle.cuh>
#include <andes/core/type_annotation.cuh>
#include <andes/core/holder_chain.cuh>
#include <andes/core/flow_types.cuh>
#include <andes/core/future.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/dummy_context.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/local_vector.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/operations/reduce.cuh>
#include <andes/core/wave.cuh>
#include <andes/core/frontier.cuh>

namespace andes {

// SFINAE detector for `T::default_value()`. We can't use C++20
// `requires { T::default_value(); }` directly because some reducers (notably
// ReducerWrapper) declare default_value() as `__device__`-only, and CUDA 12.4's
// nvcc rejects a requires-expression that calls a function unreachable from
// the current execution space (12.8 is more permissive). `std::void_t` checks
// expression well-formedness via `decltype` instead, which doesn't care about
// __device__ / __host__ qualifiers — making the detector portable across
// nvcc versions.
namespace task_detail {
    template<typename T, typename = void>
    struct has_default_value : std::false_type {};

    template<typename T>
    struct has_default_value<T, std::void_t<decltype(T::default_value())>>
        : std::true_type {};
}

/// Trait: true if T is a non-void type whose executor_type is also non-void.
template<typename T, typename = void>
struct has_valid_executor : std::false_type {};
template<typename T>
struct has_valid_executor<T, std::void_t<typename std::remove_reference_t<T>::executor_type>>
    : std::bool_constant<!std::is_void_v<typename std::remove_reference_t<T>::executor_type>> {};

// Forward declaration from finalized_flow.cuh
template<typename T> 
struct ExtractCudaTupleTypes;

/**
 * @brief Find index of operation type in holder chain
 * 
 * @tparam Op Operation type to find
 * @tparam HolderChain Chain to search
 * @tparam StartIdx Starting index
 * @tparam NumHolders Total number of holders
 */
template<operator_type Op, typename HolderChain, size_t StartIdx, size_t NumHolders>
struct FindOperationIndex {
    template<size_t Idx>
    static constexpr size_t find() {
        if constexpr (Idx >= NumHolders) {
            return NumHolders;
        } else {
            using h = typename HolderChain::template holder_at<Idx>;
            if constexpr (h::operation == Op) {
                return Idx;
            } else {
                return find<Idx + 1>();
            }
        }
    }
    
    static constexpr size_t value = find<StartIdx>();
};

/// Convenience alias for finding AGGREGATE operations
template<typename HolderChain, size_t StartIdx, size_t NumHolders>
using FindAggregateIndex = FindOperationIndex<operator_type::AGGREGATE, HolderChain, StartIdx, NumHolders>;

/// Variadic core: returns the first arg from any parameter pack of size
/// >= 1. CudaTuple uses `.apply()` to spread its elements into this
/// functor; non-tuple values call it directly with a single arg (so the
/// pack-of-one trivially returns the value itself). Wrapped in a struct
/// rather than a lambda because nvcc disallows generic extended
/// __host__ __device__ lambdas — and the struct keeps the parameter
/// pack scaling to tuples of any arity.
struct FirstOfPack {
    template<typename First, typename... Rest>
    __host__ __device__ constexpr auto operator()(First first, Rest...) const {
        return first;
    }
};

/// Aggregate field-count probe. Uses the classic `universal_init` SFINAE
/// trick: a class with an implicit conversion to any type, used to brace-
/// initialise the target. `T{any{}, any{}, ...}` is well-formed iff T can
/// accept that many initialisers — which holds for aggregates with N or
/// more declared fields (extras default-init when N is below the count).
///
/// Combined with the largest-first ladder below, this finds the EXACT
/// field count for an aggregate (the maximum N for which N+1 initialisers
/// no longer compiles).
struct first_field_universal_init {
    template<typename U> constexpr operator U() const noexcept;
};

template<typename T, size_t N, typename Indices = std::make_index_sequence<N>, typename = void>
struct is_brace_constructible_n : std::false_type {};

template<typename T, size_t N, size_t... Is>
struct is_brace_constructible_n<T, N, std::index_sequence<Is...>,
    std::void_t<decltype(T{((void)Is, first_field_universal_init{})...})>>
    : std::true_type {};

template<typename T, size_t N>
inline constexpr bool is_brace_constructible_n_v = is_brace_constructible_n<T, N>::value;

/// Exact aggregate field count in [1..8], else 0 (meaning "not in range,
/// use slow path"). We search for the unique N where `T{N initialisers}`
/// compiles AND `T{N+1 initialisers}` fails. That excludes both
/// over-estimates (an N-field struct where extras default-init makes
/// `T{N-K args}` compile for any K <= N) and out-of-range types: a
/// 9-field aggregate has `T{8 args}` succeeding (9th default-init'd) so
/// a naive max-search returns 8, but `auto [a,b,c,d,e,f,g,h] = v` would
/// then fail because the structured binding requires EXACTLY 9 names
/// for a 9-field aggregate. The N+1-fails clause catches that.
template<typename T, size_t Probe>
struct aggregate_field_count_at_or_below
    : std::integral_constant<size_t,
        (is_brace_constructible_n_v<T, Probe>
         && !is_brace_constructible_n_v<T, Probe + 1>)
            ? Probe
            : aggregate_field_count_at_or_below<T, Probe - 1>::value> {};

template<typename T>
struct aggregate_field_count_at_or_below<T, 0> : std::integral_constant<size_t, 0> {};

template<typename T>
inline constexpr size_t aggregate_field_count_v =
    aggregate_field_count_at_or_below<T, 8>::value;

/// Extract the FIRST field of a value type for the reducer-first-writer
/// check. The REDUCE handler compares `first_field_of(old_value)` to
/// `first_field_of(default_value())` to decide whether the calling thread
/// was the unique first writer of the accumulator. Using the whole value
/// is unsafe for multi-field reducers because separate per-field atomics
/// can race — see the comment at the call site (andes_fuzz bugs #8 + #11).
///
/// Three viable code shapes covered by the fast path:
///   - `CudaTuple<Ts...>`     — unpack via `.apply(FirstOfPack{})`
///   - Built-in scalar         — value IS its own first field
///   - Aggregate struct (1..8 fields) — structured-binding decomposition
///     after probing the field count via `aggregate_field_count_v`. This
///     lets opaque multi-field reducers (e.g. `Pair{int a, int b}` with
///     legacy `accumulate(Pair*, Pair) -> Pair`) get the cheap value-
///     compare gate the runtime relies on for unique-writer detection.
///
/// Anything else falls through to whole-value compare and the REDUCE
/// handler takes the unconditional-`try_finalize()` slow path (correct
/// but pays one atomicCAS per block-rank-0 thread). The
/// `is_first_field_decomposable_v` predicate below tells the runtime
/// when the fast path is safe.
///
/// Convention: when the user reducer's `accumulate()` performs multiple
/// atomic ops, the FIRST atomic in source order must correspond to the
/// FIRST field of the returned value (e.g. the first atomicAdd targets
/// `acc->a` and the return is `{a, b}` not `{b, a}`). Reducers that
/// violate this convention may fail unique-writer detection.
template<typename T>
__host__ __device__ constexpr auto first_field_of(const T& v) {
    if constexpr (is_cuda_tuple_v<T>) {
        return v.apply(FirstOfPack{});
    } else if constexpr (std::is_arithmetic_v<T>) {
        return v;
    } else if constexpr (std::is_aggregate_v<T>) {
        constexpr size_t N = aggregate_field_count_v<T>;
        if constexpr      (N == 1) { auto& [a] = v; return a; }
        else if constexpr (N == 2) { auto& [a, b] = v; return a; }
        else if constexpr (N == 3) { auto& [a, b, c] = v; return a; }
        else if constexpr (N == 4) { auto& [a, b, c, d] = v; return a; }
        else if constexpr (N == 5) { auto& [a, b, c, d, e] = v; return a; }
        else if constexpr (N == 6) { auto& [a, b, c, d, e, f] = v; return a; }
        else if constexpr (N == 7) { auto& [a, b, c, d, e, f, g] = v; return a; }
        else if constexpr (N == 8) { auto& [a, b, c, d, e, f, g, h] = v; return a; }
        else                       { return v; }  // 0 fields or > 8 — slow path
    } else {
        return v;
    }
}

/// True when `first_field_of(T)` returns a strict subobject (or the value
/// itself, for scalars and CudaTuple). False for opaque types we can't
/// decompose — the REDUCE handler then uses the unconditional
/// `try_finalize()` slow path instead of relying on value-compare.
///
/// Dispatched via partial specialization rather than a single
/// `inline constexpr bool ... = A || B || (C && D)` expression on purpose:
/// the latter ODR-uses `aggregate_field_count_v<T>` for EVERY T it sees,
/// which triggered eager template instantiation that conflicted with
/// later-defined flow machinery in the same TU during testing. The
/// specialization below only instantiates `aggregate_field_count_v<T>`
/// when `is_aggregate_v<T>` is actually true.
template<typename T, bool = std::is_aggregate_v<T>>
struct is_first_field_decomposable
    : std::bool_constant<is_cuda_tuple_v<T> || std::is_arithmetic_v<T>> {};

template<typename T>
struct is_first_field_decomposable<T, /*is_aggregate=*/true>
    : std::bool_constant<(aggregate_field_count_v<T> >= 1)
                       && (aggregate_field_count_v<T> <= 8)> {};

template<typename T>
inline constexpr bool is_first_field_decomposable_v =
    is_first_field_decomposable<T>::value;

/// Convenience alias for finding REDUCE operations
template<typename HolderChain, size_t StartIdx, size_t NumHolders>
using FindReduceIndex = FindOperationIndex<operator_type::REDUCE, HolderChain, StartIdx, NumHolders>;

/// Convenience alias for finding CARRY operations
template<typename HolderChain, size_t StartIdx, size_t NumHolders>
using FindCarryIndex = FindOperationIndex<operator_type::CARRY, HolderChain, StartIdx, NumHolders>;

/**
 * @brief Convert CudaTuple to DeviceFuture pointer type
 * 
 * @tparam T CudaTuple type
 */
template<typename T>
struct TupleToDeviceFuture;

template<typename... Ts>
struct TupleToDeviceFuture<CudaTuple<Ts...>> {
    using type = DeviceFuture<Ts...>*;
};

/**
 * @brief Type trait to detect DeviceFuture pointer types
 * 
 * @tparam T Type to check
 */
template<typename T>
struct is_device_future_ptr : std::false_type {};

template<typename... ResultTypes>
struct is_device_future_ptr<DeviceFuture<ResultTypes...>*> : std::true_type {};

// Detect if any holder in HCT is WHILE_CONDITION or WHILE_BODY.
// Tasks containing these holders pass their DeviceFuture inputs forward to another
// task rather than consuming them; the downstream task does the cleanup.
template<typename HCT, size_t... Is>
constexpr bool chain_passes_device_future_impl(std::index_sequence<Is...>) {
    return ((HCT::template holder_at<Is>::operation == operator_type::WHILE_CONDITION ||
             HCT::template holder_at<Is>::operation == operator_type::WHILE_BODY) || ...);
}
template<typename HCT>
constexpr bool chain_passes_device_future() {
    return chain_passes_device_future_impl<HCT>(
        std::make_index_sequence<HCT::num_holders>{});
}

// Free a single flow-managed DeviceFuture arg once execute_chain has consumed it.
template<typename T>
__device__ void free_consumed_device_future(T& arg) {
    if constexpr (is_device_future_ptr<std::decay_t<T>>::value) {
        if (arg != nullptr && arg->flow_managed) {
            if (andes::claim_framework_slot(arg, arg->fw_slot)) {
                andes::global_free(arg);
            }
        }
    }
}
template<typename... ArgTypes, size_t... Is>
__device__ void free_consumed_device_futures_impl(ArgPack<ArgTypes...>& args,
                                                   std::index_sequence<Is...>) {
    (..., free_consumed_device_future(args.template get<Is>()));
}
// Free all flow-managed DeviceFuture inputs in an ArgPack. Call after execute_chain.
template<typename... ArgTypes>
__device__ void free_consumed_device_futures(ArgPack<ArgTypes...>& args) {
    free_consumed_device_futures_impl(args, std::make_index_sequence<sizeof...(ArgTypes)>{});
}

/**
 * @brief Extract dimension count from DIMS type
 * 
 * @tparam T Type to extract from
 * @return Number of dimensions
 */
template<typename T>
constexpr uint32_t extract_n_dims() {
    return 1;  // Default
}

template<uint32_t N>
constexpr uint32_t extract_n_dims<DIMS<N>>() {
    return N;
}

/**
 * @brief Kernel to construct FlowTask on device
 * 
 * @tparam FlowTaskType Task type to construct
 * @tparam HolderChainType Chain of operation holders
 * @tparam TaskPathType Task path type
 * @tparam N_DIMS Number of dimensions
 * @tparam Args Argument types
 */
template<typename FlowTaskType, typename HolderChainType, typename TaskPathType, uint32_t N_DIMS, typename... Args>
__global__ void construct_flow_task_kernel(FlowTaskType* d_task, HolderChainType holder_chain, ArgPack<Args...> args, std::remove_reference_t<TaskPathType>* task_path_ptr, DIMS<N_DIMS> dims) {
    new(d_task) FlowTaskType(holder_chain, args, task_path_ptr, dims);
}

// Forward declarations
template<typename TaskPathType, size_t TaskIndex, typename HolderChainType, uint32_t N_DIMS, uint32_t BlockSize, typename InitialArgsTuple, typename... Args>
struct FlowTask;

// Metadata container for tasks
template<typename MetadataType = void>
struct TaskMetadata {
    MetadataType* data;
    
    __host__ __device__ TaskMetadata() : data(nullptr) {}
    __host__ __device__ TaskMetadata(MetadataType* d) : data(d) {}
    
    __device__ MetadataType* get() { return data; }
    __device__ const MetadataType* get() const { return data; }
};

// Specialization for no metadata
template<>
struct TaskMetadata<void> {
    __host__ __device__ TaskMetadata() {}
    __device__ void* get() { return nullptr; }
    __device__ const void* get() const { return nullptr; }
};

// Helper to get flow_type_pairs, handling void TaskPathType
template<typename TaskPathType, typename InitialArgsTuple, bool IsVoid = std::is_void_v<std::remove_reference_t<TaskPathType>>>
struct GetFlowTypePairs {
    using type = typename std::remove_reference_t<TaskPathType>::template WithInitialArgs<InitialArgsTuple>::flow_type_pairs;
};

template<typename TaskPathType, typename InitialArgsTuple>
struct GetFlowTypePairs<TaskPathType, InitialArgsTuple, true> {
    using type = void;  // Dummy type for standalone mode
};

// Forward declarations for helpers used in FlowTask
template<typename ArgsTuple>
struct ExtractArgsForSubflow;

template<typename ArgsTuple>
struct ExtractArgsForWhileBody;

// Helper to get injected_chain_type, handling void TaskPathType
template<typename TaskPathType, typename = void>
struct GetInjectedChain {
    using type = CudaTuple<>;  // Empty tuple if no injected chain
};

template<typename TaskPathType>
struct GetInjectedChain<TaskPathType, std::enable_if_t<!std::is_void_v<TaskPathType>>> {
    using type = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
};

/// Detect whether a HolderChain ends with a REDUCE whose reducer supports fast-path tree reduction
template<typename HolderChainType>
struct LastHolderIsFastReduce {
    static constexpr size_t N = HolderChainType::num_holders;
    
    template<size_t Num, typename = void>
    struct check : std::false_type {};
    
    template<size_t Num>
    struct check<Num, std::enable_if_t<(Num > 0)>> {
        using last_holder = typename HolderChainType::template holder_at<Num - 1>;
        
        template<typename H, typename = void>
        struct has_supports_fast : std::false_type {};
        
        template<typename H>
        struct has_supports_fast<H, std::void_t<decltype(H::lambda_type::supports_fast_reduce)>>
            : std::bool_constant<H::lambda_type::supports_fast_reduce> {};
        
        static constexpr bool value = 
            (last_holder::operation == operator_type::REDUCE) && has_supports_fast<last_holder>::value;
    };
    
    static constexpr bool value = check<N>::value;
};


// Lightweight context for typed kernels — minimal register footprint
template<uint32_t BS>
struct LightCtx {
    smem_allocator& alloc;
    uint64_t tid;
    uint32_t block_rank_val;
    bool filter_passed = true;
    static constexpr uint32_t block_size = BS;

    __device__ uint64_t get_task_id() const { return tid; }
    __device__ uint64_t get_tid() const { return tid; }
    __device__ uint32_t get_block_rank() const { return block_rank_val; }
    __device__ auto get_block_team() const {
        // CUDA 12: tiled_partition supports all power-of-2 sizes up to blockDim.x.
        // In typed kernels blockDim.x == BS so meta_group_size==1 folds to a constant,
        // giving the same zero register overhead as the old LightBlockTeam path.
        return cooperative_groups::tiled_partition<BS>(cooperative_groups::this_thread_block());
    }
    // Sub-block tile of N threads partitioned off the block team. Users who
    // want cooperative tiles within a block call this with the tile width
    // they need — N must be a power-of-2 divisor of BS.
    template<uint32_t N>
    __device__ auto get_tile_team() const {
        return cooperative_groups::tiled_partition<N>(get_block_team());
    }
    __device__ void* allocate(uint32_t n_bytes) { return alloc.allocate(n_bytes); }
    template<typename Group>
    __device__ void* allocate(uint32_t n_bytes, Group& team) {
        void* ptr = nullptr;
        if (team.thread_rank() == 0) ptr = alloc.allocate(n_bytes);
        ptr = team.shfl(ptr, 0);
        return ptr;
    }
    __device__ void kill_task() { filter_passed = false; }
};

// POD struct for typed kernels — no vtable, decoupled from FlowTask
template<typename HolderChainType, typename TaskPathType, uint32_t BS, size_t TIdx, typename InitialArgsTuple, typename... Args>
struct KernelArgs {
    ArgPack<Args...> args;
    HolderChainType holder_chain;
    TaskPathType* task_path_ptr;
    ReducerMetadataBase* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    ReducerMetadataBase* parent_reducer_ptr;
    static constexpr uint32_t block_size = BS;
    static constexpr size_t task_index = TIdx;
    using initial_args_tuple = InitialArgsTuple;
    using holder_chain_type_alias = HolderChainType;
    using task_path_type = TaskPathType;
};

/// Compile-time: compute the ArgPack output type of running holders [I..Stop) starting from InputArgPack.
template<size_t I, size_t Stop, typename HolderChainType, typename InputArgPack, typename = void>
struct CloseOutputType {
    using type = InputArgPack;  // I >= Stop: identity
};

template<size_t I, size_t Stop, typename HolderChainType, typename... InArgs>
struct CloseOutputType<I, Stop, HolderChainType, ArgPack<InArgs...>, std::enable_if_t<(I < Stop)>> {
    using holder_type = typename HolderChainType::template holder_at<I>;
    using raw_result = typename ComputeHolderOutput<holder_type, DummyContext, InArgs...>::type;

    template<typename Result>
    struct ToArgPack;
    template<typename... Ts>
    struct ToArgPack<CudaTuple<Ts...>> { using type = ArgPack<Ts...>; };

    using result_as_argpack = typename ToArgPack<raw_result>::type;
    using type = typename CloseOutputType<I + 1, Stop, HolderChainType, result_as_argpack>::type;
};

/// Recursively execute holders [I..Stop) in a typed kernel, converting CudaTuple→ArgPack between steps.
template<size_t I, size_t Stop, typename HolderChainType, typename Ctx, typename ArgPackType>
__device__ auto run_holder_chain(HolderChainType& holders, Ctx& ctx, ArgPackType& args) {
    if constexpr (I >= Stop) {
        return args;
    } else {
        auto result = args.apply_with_context(holders.holders.template get<I>().lambda, ctx);
        if constexpr (I + 1 >= Stop) {
            return result;
        } else {
            auto next_args = tuple_to_argpack(result);
            return run_holder_chain<I + 1, Stop>(holders, ctx, next_args);
        }
    }
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_run_kernel(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks, void* close_dest) {
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS>;
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t N = HCT::num_holders;
    constexpr bool last_is_close = (HCT::template holder_at<N - 1>::operation == operator_type::CLOSE);
    // Run all holders, or all-but-last if last is CLOSE
    constexpr size_t run_count = last_is_close ? (N - 1) : N;

    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], executor->smem_bytes);
    auto local_args = kargs.args;
    uint32_t tasks_per_cuda_block = blockDim.x / BS;
    uint32_t local_task_id = threadIdx.x / BS;
    uint32_t block_rank = threadIdx.x % BS;

    for (uint64_t base = blockIdx.x * tasks_per_cuda_block; base < n_logical_tasks; base += gridDim.x * tasks_per_cuda_block) {
        uint64_t logical_tid = base + local_task_id;
        bool valid = (logical_tid < n_logical_tasks && local_task_id < tasks_per_cuda_block);
        LCtx ctx{allocator, valid ? logical_tid : 0, block_rank};
        if (valid) {
            if constexpr (run_count == 0) {
                // CLOSE-only group: thread 0 writes input args directly
                if (logical_tid == 0 && block_rank == 0 && close_dest != nullptr) {
                    using dest_type = decltype(local_args);
                    *static_cast<dest_type*>(close_dest) = local_args;
                }
            } else {
                auto result = run_holder_chain<0, run_count>(kargs.holder_chain, ctx, local_args);
                if constexpr (last_is_close) {
                    // First thread of first logical task writes result to pre-allocated next task args
                    if (logical_tid == 0 && block_rank == 0 && close_dest != nullptr) {
                        auto result_pack = tuple_to_argpack(result);
                        using dest_type = decltype(result_pack);
                        *static_cast<dest_type*>(close_dest) = result_pack;
                    }
                }
            }
        }
    }
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_reduce_kernel(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks, uint32_t n_blocks_launched) {
    using HCT = typename KArgs::holder_chain_type_alias;
    using reducer_wrapper_type = typename HCT::template holder_at<HCT::num_holders - 1>::lambda_type;
    using value_type = typename reducer_wrapper_type::value_type;
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS>;

    // Detect the standalone-reduce case: the holder chain contains only the
    // reducer (no upstream transform fused in). This happens when an upstream
    // op (e.g. transform with mismatched block_size, or filter) creates a task
    // boundary, so the reduce kernel runs against per-task args directly.
    constexpr bool first_is_reducer =
        HCT::template holder_at<0>::operation == operator_type::REDUCE;

    extern __shared__ uint32_t smem[];
#if ANDES_REDUCE_USE_TREE
    value_type* reduce_buf = reinterpret_cast<value_type*>(smem);
    uint32_t reduce_smem_used = blockDim.x * sizeof(value_type);
    reduce_smem_used = ((reduce_smem_used - 1) / 16 + 1) * 16;
    auto allocator = smem_allocator((uint32_t*)((char*)smem + reduce_smem_used), executor->smem_bytes);
#else
    auto allocator = smem_allocator(&smem[0], executor->smem_bytes);
#endif
    auto local_args = kargs.args;
    value_type local_accum = reducer_wrapper_type::default_value();
    uint32_t tasks_per_cuda_block = blockDim.x / BS;
    uint32_t local_task_id = threadIdx.x / BS;
    uint32_t block_rank = threadIdx.x % BS;

    for (uint64_t base = blockIdx.x * tasks_per_cuda_block; base < n_logical_tasks; base += gridDim.x * tasks_per_cuda_block) {
        uint64_t logical_tid = base + local_task_id;
        bool valid = (logical_tid < n_logical_tasks && local_task_id < tasks_per_cuda_block);
        if (valid) {
            LCtx ctx{allocator, logical_tid, block_rank};
            if constexpr (first_is_reducer) {
                // Standalone reduce: args already hold the per-task value(s).
                // Pull the value out directly and combine, without invoking the
                // reducer's operator() (which would atomically commit too early).
                if (block_rank == 0) {
                    auto val = local_args.template get<0>();
                    local_accum = reducer_wrapper_type::combine(local_accum, val);
                }
            } else {
                auto& transform_lambda = kargs.holder_chain.holders.template get<0>().lambda;
                auto result = local_args.apply_with_context(transform_lambda, ctx);
                if (block_rank == 0) {
                    // With auto-wrap on the transform return type, the lambda may
                    // return either CudaTuple<T> (legacy) or a raw scalar T (new).
                    if constexpr (is_cuda_tuple<decltype(result)>::value) {
                        local_accum = reducer_wrapper_type::combine(local_accum, result.template get<0>());
                    } else {
                        local_accum = reducer_wrapper_type::combine(local_accum, result);
                    }
                }
            }
        }
    }

#if ANDES_REDUCE_USE_TREE
    reduce_buf[threadIdx.x] = (block_rank == 0) ? local_accum : reducer_wrapper_type::default_value();
    __syncthreads();
    value_type val = reduce_buf[threadIdx.x];

    auto combine = [](value_type a, value_type b) { return reducer_wrapper_type::combine(a, b); };
    // BS in [2,31]: whole block fits in one sub-warp tile. BS==1 launches at
    // ExecutorBlockSize (>=32) and falls into the multi-warp path.
    constexpr uint32_t tile_width = (BS >= 2 && BS < 32) ? BS : 32u;
    auto warp = cooperative_groups::tiled_partition<tile_width>(cooperative_groups::this_thread_block());
    val = cooperative_groups::reduce(warp, val, combine);

    if constexpr (tile_width < 32) {
        if (warp.thread_rank() == 0) reduce_buf[0] = val;
    } else {
        uint32_t warp_id = threadIdx.x / 32;
        if (warp.thread_rank() == 0) reduce_buf[warp_id] = val;
        __syncthreads();
        if (warp_id == 0) {
            val = (warp.thread_rank() < blockDim.x / 32) ? reduce_buf[warp.thread_rank()] : reducer_wrapper_type::default_value();
            val = cooperative_groups::reduce(warp, val, combine);
            if (warp.thread_rank() == 0) reduce_buf[0] = val;
        }
    }

    if (threadIdx.x == 0) {
        using reducer_type = std::decay_t<reducer_wrapper_type>;
        auto* meta = static_cast<ReducerMetadata<reducer_type>*>(kargs.reducer_ptr);
        reducer_wrapper_type::commit(&meta->reducer.accumulator, reduce_buf[0]);
    }
#else
    if (block_rank == 0) {
        using reducer_type = std::decay_t<reducer_wrapper_type>;
        auto* meta = static_cast<ReducerMetadata<reducer_type>*>(kargs.reducer_ptr);
        reducer_wrapper_type::commit(&meta->reducer.accumulator, local_accum);
    }
#endif
}

template<typename TaskPathType, size_t TaskIndex, typename HolderChainType, uint32_t N_DIMS, uint32_t BlockSize, typename InitialArgsTuple, typename... Args>
struct FlowTask : public GpuTaskBase {
    static constexpr uint32_t block_size = BlockSize;
    static constexpr size_t task_index = TaskIndex;
    using task_path_type = TaskPathType;
    using initial_args_tuple = InitialArgsTuple;
    using holder_chain_type_alias = HolderChainType;
    
    // Pre-computed type information for the original flow (computed once, shared by all tasks)
    using flow_type_pairs = typename GetFlowTypePairs<TaskPathType, InitialArgsTuple>::type;
    
    // Compute carried type from InitialArgsTuple
    using injected_chain_type = typename GetInjectedChain<TaskPathType>::type;
    using full_holder_chain = typename ConvertTupleToHolderChain<injected_chain_type>::type;
    
    // Create a context with initial_args_tuple for FindCarryTypes
    struct DummyContextWithInitialArgs : DummyContext {
        using initial_args_tuple = InitialArgsTuple;
        using carried_type = CudaTuple<>;
    };
    
    template<typename TP, typename = void>
    struct ComputeCarriedType { using type = CudaTuple<>; };
    
    template<typename TP>
    struct ComputeCarriedType<TP, std::enable_if_t<!std::is_void_v<TP>>> {
        using type = typename std::remove_reference_t<TP>::template GetCarriedTypeForGroup<TaskIndex, InitialArgsTuple>::type;
    };
    
    using carried_type = typename ComputeCarriedType<TaskPathType>::type;
    
    static constexpr bool has_fast_reduce = LastHolderIsFastReduce<HolderChainType>::value;
    
    HolderChainType holder_chain;
    ArgPack<Args...> args;
    std::remove_reference_t<TaskPathType>* task_path_ptr;
    DIMS<N_DIMS> dims;  // Dimension object for this task
    
    __host__ __device__ FlowTask(HolderChainType h, ArgPack<Args...> a, std::remove_reference_t<TaskPathType>* tp, DIMS<N_DIMS> d, uint32_t n_threads = 1)
        : GpuTaskBase(n_threads, BlockSize), holder_chain(h), args(a), task_path_ptr(tp), dims(d) {
        
        // Set devirtualized run pointer
        run_direct = &FlowTask::run_trampoline;

        // Enable typed kernel for tasks that end with REDUCE (fast path) or CLOSE
        // but not for FOR_EACH or other spawning operations
        if constexpr (has_fast_reduce || has_close_ending) {
            fast_reduce = true;
        }
    }

    /// Static trampoline that casts to concrete type and calls run() directly (no vtable)
    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<FlowTask*>(base)->run(allocator, round, tid, block_id);
    }

    static constexpr bool has_close_ending = []() constexpr {
        if constexpr (HolderChainType::num_holders > 0) {
            if constexpr (HolderChainType::template holder_at<HolderChainType::num_holders - 1>::operation != operator_type::CLOSE)
                return false;
            // Disable typed kernel path if any holder before CLOSE is a FILTER
            return ![]<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return ((HolderChainType::template holder_at<Is>::operation == operator_type::FILTER) || ...);
            }(std::make_index_sequence<HolderChainType::num_holders - 1>{});
        }
        return false;
    }();

    /// CDP: launch a typed kernel from device code
    __device__ void launch_custom_kernel(void* executor_ptr, uint32_t round, uint64_t n_logical_tasks, uint32_t n_blocks, uint32_t smem_bytes) override {
        if constexpr (has_valid_executor<TaskPathType>::value) {
        using executor_type = typename std::remove_reference_t<TaskPathType>::executor_type;
        auto* executor = static_cast<executor_type*>(executor_ptr);
        // For BS=1, no team sync needed — launch with ExecutorBlockSize for occupancy.
        // For BS>1, launch with BS so __syncthreads() covers the full cooperative group.
        uint32_t block_sz = (BlockSize == 1) ? executor_type::ExecutorBlockSize : BlockSize;

        using KArgs = KernelArgs<HolderChainType, std::remove_reference_t<TaskPathType>, BlockSize, TaskIndex, InitialArgsTuple, Args...>;
        KArgs kargs{
            this->args,
            this->holder_chain,
            this->task_path_ptr,
            this->reducer_ptr,
            this->future_ptr,
            this->carry_ptr,
            this->parent_reducer_ptr
        };

        if constexpr (has_fast_reduce) {
            using reducer_wrapper_type = typename HolderChainType::template holder_at<HolderChainType::num_holders - 1>::lambda_type;
            uint32_t capped_blocks = n_blocks < executor->max_blocks() ? n_blocks : executor->max_blocks();
#if ANDES_REDUCE_USE_TREE
            uint32_t reduce_smem = block_sz * sizeof(typename reducer_wrapper_type::value_type);
            reduce_smem = ((reduce_smem - 1) / 16 + 1) * 16;
            uint32_t total_smem = reduce_smem + smem_bytes;
#else
            uint32_t total_smem = smem_bytes;
#endif
            typed_reduce_kernel<KArgs, executor_type><<<capped_blocks, block_sz, total_smem, cudaStreamFireAndForget>>>(
                kargs, executor, n_logical_tasks, capped_blocks);
            ANDES_STATS_INC(stats_cdp_launches);

            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (this->reducer_ptr != nullptr) {
                    this->reducer_ptr->try_finalize();
                }
                auto* next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                    make_arg_pack(), this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true);
                if (next) executor->defer(next);
            }
        } else if constexpr (has_close_ending) {
            // Compute the output type of holders before the final CLOSE
            constexpr size_t run_count = HolderChainType::num_holders - 1;
            using close_output = typename CloseOutputType<0, run_count, HolderChainType, ArgPack<Args...>>::type;

            // Pre-create continuation task with correct arg shape; kernel fills in the values
            void* close_dest = nullptr;
            GpuTaskBase* next = nullptr;
            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                close_output default_args{};
                next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                    default_args, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                    &close_dest);
            }

            uint32_t capped_blocks = n_blocks < executor->max_blocks() ? n_blocks : executor->max_blocks();
            typed_run_kernel<KArgs, executor_type><<<capped_blocks, block_sz, smem_bytes, cudaStreamFireAndForget>>>(
                kargs, executor, n_logical_tasks, close_dest);
            ANDES_STATS_INC(stats_cdp_launches);

            if (next) executor->defer(next);
        }
        } // end if constexpr (has_executor)
    }

public:
    
    // Override with compile-time optimized versions
    __device__ uint64_t get_total_threads() const override {
        return n_threads_in_task * BlockSize;
    }
    
    __device__ uint64_t map_to_logical_tid(uint64_t internal_tid) const override {
        if constexpr (BlockSize == 1) {
            return internal_tid;
        } else {
            return internal_tid / BlockSize;
        }
    }
    
    __device__ uint64_t map_to_block_id(uint64_t internal_tid) const override {
        if constexpr (BlockSize == 1) {
            return 0;
        } else {
            return internal_tid % BlockSize;
        }
    }
    
    // Explicit copy constructors
    FlowTask(const FlowTask& other) = default;
    FlowTask(FlowTask&& other) = default;
    FlowTask& operator=(const FlowTask& other) = default;
    FlowTask& operator=(FlowTask&& other) = default;
    
    // Static method to construct FlowTask on device with proper vtable
    static FlowTask* copy_to_device(HolderChainType holder_chain, ArgPack<Args...> args, std::remove_reference_t<TaskPathType>* task_path_ptr = nullptr, DIMS<N_DIMS> dims = DIMS<N_DIMS>(1)) {
        FlowTask* d_task;
        cudaMalloc(&d_task, sizeof(FlowTask));
        
        // Launch kernel to construct on device
        construct_flow_task_kernel<FlowTask, HolderChainType, TaskPathType, N_DIMS><<<1, 1>>>(d_task, holder_chain, args, task_path_ptr, dims);
        cudaDeviceSynchronize();
        
        return d_task;
    }
    
    __host__ __device__ void debug_print_addresses() const {
        #ifdef __CUDA_ARCH__
        printf("Device FlowTask: this=%p, holder_chain=%p, args=%p, sizeof(FlowTask)=%zu\n", 
               (void*)this, (void*)&holder_chain, (void*)&args, sizeof(*this));
        #else
        printf("Host FlowTask: this=%p, holder_chain=%p, args=%p, sizeof(FlowTask)=%zu\n", 
               (void*)this, (void*)&holder_chain, (void*)&args, sizeof(*this));
        #endif
        holder_chain.debug_print_addresses();
    }
    
    template<typename... OutputArgs>
    __device__ GpuTaskBase* getNextTask(OutputArgs... output_args) {
        // Legacy - should not be called without is_first
        static_assert(sizeof...(OutputArgs) == 0, "getNextTask requires is_first parameter");
        return nullptr;
    }
    
    // Create a subtask at the SAME TaskIndex (for recurse)
    template<typename... SubArgs>
    __device__ GpuTaskBase* create_subtask(SubArgs... sub_args) {
        auto arg_pack = make_arg_pack(sub_args...);
        // Same TaskIndex, same group — child re-enters this fused group
        // parent_reducer_ptr = our reducer_ptr so subtask decrements pending_defers on completion
        return task_path_ptr->template createNextTask<TaskIndex, InitialArgsTuple>(
            arg_pack,
            this->reducer_ptr,
            this->future_ptr,
            this->carry_ptr,
            this->reducer_ptr,  // subtask tracks completion against our reducer
            false               // subtask is never is_first
        );
    }

    template<typename... OutputArgs>
    __device__ GpuTaskBase* getNextTask(bool is_first, OutputArgs... output_args) {
        if constexpr (TaskIndex + 1 < TaskPathType::task_count) {
            // Check if we have a single ArgPack argument to avoid double-wrapping
            if constexpr (sizeof...(OutputArgs) == 1 && (is_arg_pack_v<OutputArgs> || ...)) {
                auto output_pack = (output_args, ...); // Get the single ArgPack
                return task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(output_pack, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, is_first);
            } else {
                auto output_pack = make_arg_pack(output_args...);
                return task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(output_pack, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, is_first);
            }
        } else {
            return nullptr;
        }
    }
    
    __device__ bool run(smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        
        //printf("FlowTask::run() START: round=%u, tid=%llu, block_id=%u\n", round, tid, block_id);
        if constexpr (std::is_same_v<std::remove_reference_t<TaskPathType>, void>) {
            // No TaskPath - standalone test mode, just execute chain
            DummyContext dummy_ctx;
            execute_chain<0>(args, dummy_ctx);
            return dummy_ctx.filter_passed;
        } else {
            andes_assert(task_path_ptr != nullptr, "task_path_ptr is null at run() entry! TaskIndex=", TaskIndex, " this=", (uint64_t)this, "\n");
            // Full mode with TaskPath and executor
            auto ctx = task_path_ptr->make_context(this, allocator, round, tid, block_id);
            
            // Execute the chain
            auto results = execute_chain<0>(args, ctx);

            // Free any flow-managed DeviceFuture inputs that execute_chain consumed.
            // WHILE_CONDITION and WHILE_BODY pass the future pointer forward to another
            // task — those tasks are responsible for cleanup instead.
            if constexpr (!chain_passes_device_future<HolderChainType>()) {
                free_consumed_device_futures(args);
            }

            // Submit next task if filter passed
            if (ctx.filter_passed) {
                // If this is the last task and we have a future, write results to it
                if constexpr (TaskIndex + 1 >= TaskPathType::task_count) {
                    if (this->future_ptr != nullptr) {
                        // Handle both ArgPack and CudaTuple results
                        if constexpr (is_arg_pack_v<decltype(results)>) {
                            // ArgPack case
                            using ResultTuple = typename std::decay_t<decltype(results)>::as_tuple_type;
                            using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                            using FutureValueType = typename std::remove_pointer<FutureType>::type;
                            auto* future = reinterpret_cast<FutureValueType*>(this->future_ptr);
                            future->set(argpack_to_tuple(results));
                            // If this was a flow-managed intermediary that chains to another
                            // future (SUBFLOW/DEVICE_SUBFLOW last-in-chain), free it now
                            // that the result has been propagated.
                            if (future->flow_managed && future->chained_future != nullptr) {
                                if (andes::claim_framework_slot(future, future->fw_slot)) {
                                    andes::global_free(future);
                                }
                            }
                        } else if constexpr (is_cuda_tuple<decltype(results)>::value) {
                            // CudaTuple case
                            using ResultTuple = std::decay_t<decltype(results)>;
                            using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                            using FutureValueType = typename std::remove_pointer<FutureType>::type;
                            auto* future = reinterpret_cast<FutureValueType*>(this->future_ptr);
                            future->set(results);
                            if (future->flow_managed && future->chained_future != nullptr) {
                                if (andes::claim_framework_slot(future, future->fw_slot)) {
                                    andes::global_free(future);
                                }
                            }
                        }
                    }
                }

                // Ensure results is an ArgPack
                if constexpr (is_arg_pack_v<decltype(results)>) {
                    ctx.submit_next_task(results);
                } else {
                    ctx.submit_next_task(make_arg_pack(results));
                }

                if constexpr (TaskIndex + 1 >= TaskPathType::task_count) {
                    if (this->parent_reducer_ptr != nullptr) {
                        atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
                    }
                }
            } else if (ctx.was_skipped) {
                // A user FILTER explicitly rejected this chain. If this task
                // sits at the end of its chain, mirror the success path's
                // bookkeeping: mark our future as skipped so any continuation
                // waiting on it can be cancelled by the holder-queue drain,
                // and decrement parent_reducer to balance the increment a
                // parent SUBFLOW handler did when it spawned this chain.
                //
                // Gate on ctx.was_skipped (not just !filter_passed) because
                // SUBFLOW/WHILE_BODY/REDUCE/AGGREGATE also clear filter_passed
                // to suppress automatic continuation — those aren't actual
                // filter rejections and must not propagate skip.
                if constexpr (TaskIndex + 1 >= TaskPathType::task_count) {
                    if (this->future_ptr != nullptr) {
                        if constexpr (is_arg_pack_v<decltype(results)>) {
                            using ResultTuple = typename std::decay_t<decltype(results)>::as_tuple_type;
                            using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                            auto* future = reinterpret_cast<typename std::remove_pointer<FutureType>::type*>(this->future_ptr);
                            future->set_skipped();
                        } else if constexpr (is_cuda_tuple<decltype(results)>::value) {
                            using ResultTuple = std::decay_t<decltype(results)>;
                            using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                            auto* future = reinterpret_cast<typename std::remove_pointer<FutureType>::type*>(this->future_ptr);
                            future->set_skipped();
                        }
                    }
                    if (this->parent_reducer_ptr != nullptr) {
                        atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
                    }
                }
            }

            //printf("FlowTask::run() END: round=%u, tid=%llu\n", round, tid);
            return ctx.filter_passed;
        }
    }
    
    __device__ void destroy() override {
        // Cleanup if needed
    }
    
    __device__ bool ready() const override {
        // If this task has a reducer, check if all deferred children have completed
        if (this->reducer_ptr != nullptr) {
            uint32_t pending = this->reducer_ptr->pending_defers;
            if (pending != 0) {
                return false;  // Still have pending deferred children
            }
        }

        // A task is eligible for processing once every input is "resolved" —
        // either ready (real result available) OR was_skipped (no result will
        // ever come). The drain decides at submit-time whether to execute the
        // task (no skipped inputs) or cancel its chain (any skipped input).
        return check_args_ready<0>();
    }

    // Returns true if any DeviceFuture argument is in the was_skipped state.
    // Used by drain_holder_queue to cancel the chain instead of executing the
    // task when an upstream chain was skipped.
    __device__ bool any_input_skipped() const override {
        return check_args_skipped<0>();
    }

    // Cancel this chain when an upstream got skipped. Mirrors the
    // filter_passed=false end-of-chain bookkeeping in run() so the
    // cancellation path looks identical to "ran and got filtered". The
    // caller (drain_holder_queue or close_holder_queue) frees the task
    // memory after this returns.
    __device__ void cancel_chain() override {
        if constexpr (TaskIndex + 1 >= TaskPathType::task_count) {
            // Type-deduce the output future shape exactly like the success
            // path in run() does, so we hit set_skipped() on the right
            // DeviceFuture<Ts...>* without needing a runtime tag. Even
            // though we don't have a real `results` value here, decltype()
            // is well-formed because execute_chain's type machinery is all
            // compile-time.
            if (this->future_ptr != nullptr) {
                using ChainResultType = decltype(
                    std::declval<FlowTask&>().template execute_chain<0>(
                        std::declval<ArgPack<Args...>&>(),
                        std::declval<typename std::remove_reference_t<TaskPathType>::template TaskPathContext<FlowTask>&>()
                    )
                );
                if constexpr (is_arg_pack_v<ChainResultType>) {
                    using ResultTuple = typename std::decay_t<ChainResultType>::as_tuple_type;
                    using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                    auto* future = reinterpret_cast<typename std::remove_pointer<FutureType>::type*>(this->future_ptr);
                    future->set_skipped();
                } else if constexpr (is_cuda_tuple<ChainResultType>::value) {
                    using FutureType = typename TupleToDeviceFuture<std::decay_t<ChainResultType>>::type;
                    auto* future = reinterpret_cast<typename std::remove_pointer<FutureType>::type*>(this->future_ptr);
                    future->set_skipped();
                }
            }
            if (this->parent_reducer_ptr != nullptr) {
                atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
            }
        }
    }

private:
    template<size_t Index>
    __device__ bool check_args_ready() const {
        if constexpr (Index >= sizeof...(Args)) {
            return true;  // All args checked
        } else {
            using ArgType = typename std::tuple_element<Index, std::tuple<Args...>>::type;
            auto& arg = args.template get<Index>();

            // A DeviceFuture arg counts as resolved if it's ready (real
            // result) or was_skipped (no result will come). Either lets us
            // make a decision; the drain picks submit vs cancel from there.
            if constexpr (is_device_future_ptr<ArgType>::value) {
                if (arg != nullptr && !arg->is_ready() && !arg->was_skipped) {
                    return false;
                }
            }

            return check_args_ready<Index + 1>();
        }
    }

    template<size_t Index>
    __device__ bool check_args_skipped() const {
        if constexpr (Index >= sizeof...(Args)) {
            return false;
        } else {
            using ArgType = typename std::tuple_element<Index, std::tuple<Args...>>::type;
            auto& arg = args.template get<Index>();
            if constexpr (is_device_future_ptr<ArgType>::value) {
                if (arg != nullptr && arg->was_skipped) {
                    return true;
                }
            }
            return check_args_skipped<Index + 1>();
        }
    }
    
public:
    
    // Helper to cleanup flow-managed futures in args
    template<typename... ArgTypes, size_t... Is>
    __device__ void cleanup_future_args_impl(ArgPack<ArgTypes...>& args, std::index_sequence<Is...>) {
        (cleanup_single_arg(args.template get<Is>()), ...);
    }
    
    template<typename T>
    __device__ void cleanup_single_arg(T& arg) {
        // Check if arg is a Future pointer
        if constexpr (is_future_ptr_v<T>) {
            if (arg != nullptr && arg->flow_managed) {
                // Future<> (the host class) is not in the framework registry,
                // so a direct free is safe. DeviceFuture<> is registered and
                // is freed by drain_framework_registry — and is_future_ptr_v
                // does not match it, so this branch never sees DeviceFutures.
                andes::global_free(arg);
            }
        }
    }
    
    template<typename... ArgTypes>
    __device__ void cleanup_future_args(ArgPack<ArgTypes...>& args) {
        cleanup_future_args_impl(args, std::make_index_sequence<sizeof...(ArgTypes)>{});
    }
    
    /// Execute chain stopping before the last holder (REDUCE).
    /// Returns the args that would have been passed to REDUCE.
    template<size_t Index, typename CurrentArgPack, typename Context>
    __device__ auto execute_chain_compute_only(CurrentArgPack current_args, Context& ctx) {
        if constexpr (Index == 0) {
            cleanup_future_args(current_args);
        }
        constexpr size_t num_holders = HolderChainType::num_holders;
        // Stop before the last holder (the REDUCE)
        if constexpr (Index >= num_holders - 1) {
            return current_args;
        } else {
            // Reuse the normal chain logic for non-terminal holders
            auto& holder = holder_chain.holders.template get<Index>();
            // Only TRANSFORM and FILTER should appear before REDUCE in a fused group
            if constexpr (holder.operation == operator_type::TRANSFORM) {
                auto result = current_args.apply_with_context(holder.lambda, ctx);
                if constexpr (is_arg_pack_v<decltype(result)>) {
                    return execute_chain_compute_only<Index + 1>(result, ctx);
                } else {
                    return execute_chain_compute_only<Index + 1>(make_arg_pack(result), ctx);
                }
            } else if constexpr (holder.operation == operator_type::BUILD_METADATA) {
                // BUILD_METADATA passes through args unchanged but sets up reducer_ptr
                // In the fast path the reducer is already set up, just pass through
                return execute_chain_compute_only<Index + 1>(current_args, ctx);
            } else {
                // Any other operation (FILTER, etc.): pass through
                return execute_chain_compute_only<Index + 1>(current_args, ctx);
            }
        }
    }

    template<size_t Index, typename CurrentArgPack, typename Context>
    __device__ auto execute_chain(CurrentArgPack current_args, Context& ctx) {
        // Cleanup flow-managed futures in args at the start of the chain
        if constexpr (Index == 0) {
            //printf("execute_chain: cleaning up future args\n");
            cleanup_future_args(current_args);
            //printf("execute_chain: cleanup complete\n");
        }
        
        //printf("execute_chain: Index=%lu, num_holders=%lu\n", Index, (size_t)HolderChainType::num_holders);
        
        constexpr size_t num_holders = HolderChainType::num_holders;
        if constexpr (Index >= num_holders) {
            return current_args;
        } else {
            auto& holder = holder_chain.holders.template get<Index>();
            if constexpr (holder.operation == operator_type::INIT_AGGREGATE_TABLE) {
                // INIT_AGGREGATE_TABLE: deduce table type from source_index and init slot
                static_assert(Index + 1 >= num_holders,
                             "INIT_AGGREGATE_TABLE must be the last operation in a fused group");
                
                // Deduce Key/Value types the same way BUILD_METADATA does
                constexpr size_t abk_index = holder.source_index;
                using abk_input_args = typename GetInputTypesAt<flow_type_pairs, abk_index>::type;
                using original_flow_tuple = typename std::remove_reference_t<TaskPathType>::flow_chain_type;
                using original_flow_type = typename ConvertTupleToHolderChain<original_flow_tuple>::type;
                using abk_holder_type = typename original_flow_type::template holder_at<abk_index>;
                using abk_result_type = typename ApplyArgsToHolderWithContext<abk_holder_type, DummyContext, abk_input_args>::type;
                using abk_key_type = std::decay_t<decltype(std::declval<abk_result_type>().template get<0>())>;
                using abk_value_type = std::decay_t<decltype(std::declval<abk_result_type>().template get<1>())>;
                
                auto* meta = static_cast<AggregateByKeyMetadata<abk_key_type, abk_value_type>*>(ctx.current_task->reducer_ptr);
                meta->get_table()->init_slot(ctx.get_task_id());
                
                // Use init_count (not finalized_flag) to avoid conflict with aggregate_by_key
                bool should_finalize;
                if (meta->guaranteed_first) {
                    should_finalize = ctx.is_first;
                } else {
                    if (gpu_error::load_acquire(const_cast<const uint32_t*>(&meta->init_count)) == 1) {
                        should_finalize = false;
                    } else {
                        should_finalize = (atomicCAS(&meta->init_count, 0u, 1u) == 0);
                    }
                }
                if (should_finalize) {
                    auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        current_args,
                        ctx.current_task->reducer_ptr,
                        ctx.current_task->future_ptr,
                        ctx.current_task->carry_ptr,
                        ctx.current_task->parent_reducer_ptr,
                        ctx.is_first
                    );
                    andes_assert(next_task != nullptr, "global_malloc returned nullptr for INIT_AGGREGATE_TABLE continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                    ctx.executor->defer(next_task);
                }
                
                ctx.filter_passed = false;
                return current_args;
            }
            else if constexpr (holder.operation == operator_type::TRANSFORM || 
                          holder.operation == operator_type::AGGREGATE_PASSTHROUGH) {
                //printf("execute_chain: applying TRANSFORM at Index=%lu\n", Index);
                auto result = apply_holder(holder, current_args, ctx);
                //printf("execute_chain: TRANSFORM complete at Index=%lu\n", Index);
                // Only wrap in ArgPack if it's not already an ArgPack
                if constexpr (is_arg_pack_v<decltype(result)>) {
                    return execute_chain<Index + 1>(result, ctx);
                } else {
                    auto wrapped_result = make_arg_pack(result);
                    return execute_chain<Index + 1>(wrapped_result, ctx);
                }
            }
            else if constexpr (holder.operation == operator_type::FILTER) {
                ctx.filter_passed = apply_holder(holder, current_args, ctx);

                if (!ctx.filter_passed) {
                    // User filter explicitly rejected — distinguish this from
                    // filter_passed=false set by SUBFLOW/WHILE_BODY/etc. that
                    // spawn their own continuation. End-of-chain skip
                    // propagation in run() gates on was_skipped so it only
                    // fires for actual user-filter rejection.
                    ctx.was_skipped = true;
                    using success_type = decltype(execute_chain<Index + 1>(current_args, ctx));
                    return success_type{};
                }
                return execute_chain<Index + 1>(current_args, ctx);
            }
            else if constexpr (holder.operation == operator_type::RECURSE) {
                // Lift ctx into the recurse-flavoured context type so the
                // user's functor body sees `ctx.subtask(...)`. Operators
                // OUTSIDE recurse (transform/filter/etc.) see the bare
                // TaskPathContext which has no subtask method — a misplaced
                // ctx.subtask call is therefore a compile-time error.
                //
                // For the standalone-test DummyContext path (no real
                // TaskPath), just call apply_holder with the dummy ctx
                // directly — DummyContext already exposes no-op subtask
                // overloads for the trace.
                using CtxT = std::decay_t<decltype(ctx)>;
                auto invoke = [&]() {
                    if constexpr (std::is_same_v<CtxT, DummyContext>) {
                        return apply_holder(holder, current_args, ctx);
                    } else {
                        using TPCleanT = std::remove_reference_t<TaskPathType>;
                        using FlowTaskCleanT = std::remove_reference_t<decltype(*this)>;
                        typename TPCleanT::template RecurseContext<FlowTaskCleanT> rctx{ctx};
                        auto r = apply_holder(holder, current_args, rctx);
                        // Sync base-class state (filter_passed, was_skipped, …)
                        // back onto ctx. RecurseContext adds no new data
                        // members, so the slice-assign is a flat copy of all
                        // TaskPathContext fields.
                        static_cast<typename TPCleanT::template TaskPathContext<FlowTaskCleanT>&>(ctx) =
                            static_cast<typename TPCleanT::template TaskPathContext<FlowTaskCleanT>&>(rctx);
                        return r;
                    }
                };
                auto result = invoke();
                if constexpr (is_arg_pack_v<decltype(result)>) {
                    return execute_chain<Index + 1>(result, ctx);
                } else {
                    auto wrapped_result = make_arg_pack(result);
                    return execute_chain<Index + 1>(wrapped_result, ctx);
                }
            }
            else if constexpr (holder.operation == operator_type::WAVE) {
                // WAVE: self-relaunching CDP2 kernel chain, bypasses executor rounds.
                // Must be the last operation in its fused group.
                static_assert(Index + 1 >= num_holders,
                             "WAVE must be the last operation in a fused group");

                if constexpr (has_valid_executor<TaskPathType>::value) {
                    // Only block_id 0, tid 0 launches the wave
                    if (ctx.get_task_id() == 0 && ctx.block_id == 0) {
                        using TP = std::remove_reference_t<TaskPathType>;
                        using ET = typename TP::executor_type;
                        constexpr size_t continuation = TaskIndex + 1;

                        using HolderT_wave = std::decay_t<decltype(holder)>;
                        launch_wave<continuation, InitialArgsTuple,
                                    decltype(holder.lambda), decltype(holder.selector),
                                    HolderT_wave::block_size,
                                    TP, ET>(
                            holder.lambda,
                            holder.selector,
                            task_path_ptr,
                            ctx.executor,
                            this->n_threads_in_task,
                            current_args,
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.executor->smem_bytes);
                    }
                }

                ctx.filter_passed = false;
                return current_args;
            }
            else if constexpr (holder.operation == operator_type::FRONTIER) {
                // FRONTIER: double-buffered self-relaunching kernel chain.
                // Must be the last operation in its fused group.
                static_assert(Index + 1 >= num_holders,
                             "FRONTIER must be the last operation in a fused group");

                if constexpr (has_valid_executor<TaskPathType>::value) {
                    if (ctx.get_task_id() == 0 && ctx.block_id == 0) {
                        using TP = std::remove_reference_t<TaskPathType>;
                        using ET = typename TP::executor_type;
                        constexpr size_t continuation = TaskIndex + 1;

                        using HolderT_frontier = std::decay_t<decltype(holder)>;
                        launch_frontier<continuation, InitialArgsTuple,
                                        decltype(holder.lambda),
                                        decltype(holder.capacity_func),
                                        HolderT_frontier::block_size,
                                        TP, ET>(
                            holder.lambda,
                            holder.capacity_func,
                            task_path_ptr,
                            ctx.executor,
                            current_args,
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.executor->smem_bytes);
                    }
                }

                ctx.filter_passed = false;
                return current_args;
            }
            else if constexpr (holder.operation == operator_type::SUBFLOW) {
                // SUBFLOW: Like REDUCE/AGGREGATE, this breaks fusion and spawns a task
                // Must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "SUBFLOW must be the last operation in a fused group");
                
                auto* subflow_taskpath = holder.device_taskpath;
                
                // Set executor on subflow TaskPath
                subflow_taskpath->set_executor(ctx.executor, ctx.round);
                
                // Compute the subflow's result type
                using args_tuple_type = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                using subflow_result_type = typename ExtractArgsForSubflow<args_tuple_type>::template apply<std::decay_t<decltype(holder)>, decltype(ctx)>;
                
                // Allocate DeviceFuture for subflow result
                using FutureType = typename TupleToDeviceFuture<subflow_result_type>::type;
                using FutureValueType = typename std::remove_pointer<FutureType>::type;
                void* future_mem = andes::global_malloc(sizeof(FutureValueType));
                auto* subflow_future = reinterpret_cast<FutureValueType*>(future_mem);
                // Zero out memory and set flow_managed flag
                // Don't call constructor since CudaTuple may not have default constructor
                memset(subflow_future, 0, sizeof(FutureValueType));
                subflow_future->ready = false;
                subflow_future->flow_managed = true;
                subflow_future->fw_slot = andes::register_framework_alloc(future_mem);

                // Create the first task with current args and the future
                using ArgsTuple = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                auto* subflow_task = subflow_taskpath->template createNextTask<0, ArgsTuple>(
                    current_args,
                    DIMS<1>(1),
                    nullptr,
                    subflow_future,  // Pass future so subflow writes result
                    nullptr,  // Subflows don't inherit carry_ptr from parent
                    ctx.current_task->reducer_ptr,  // Pass current reducer as parent
                    true  // Subflow starts fresh — its first task is always first
                );

                andes_assert(subflow_task != nullptr, "global_malloc returned nullptr for SUBFLOW child task (parent TaskIndex=", TaskIndex, "); allocator likely exhausted\n");

                // If current task has a reducer, increment pending_defers for this subflow
                if (ctx.current_task->reducer_ptr != nullptr) {
                    atomicAdd(&ctx.current_task->reducer_ptr->pending_defers, 1);
                }

                // Run subflow Group 0 inline only when both:
                //   1. Its first holder has block_size == 1 (no thread cooperation), and
                //   2. Group 0 contains only inline-safe holders (BUILD_METADATA / FOR_EACH)
                //      so it cannot call ctx.allocate() on the parent's smem_allocator.
                // The inline run reuses ctx.shared_allocator: this is safe because SUBFLOW
                // sets ctx.filter_passed = false below (terminal position in this fused
                // group), so no further parent holder will allocate after the inline child
                // returns and possibly advances the bump pointer.  Do NOT remove that
                // filter_passed=false without re-auditing this invariant.
                using SubflowTP = typename std::decay_t<decltype(holder)>::TaskPathType_t;
                if constexpr (SubflowTP::first_group_inline_safe) {
                    subflow_task->run(ctx.shared_allocator, ctx.round, 0, 0);
                    andes::global_free(subflow_task);
                } else {
                    ctx.executor->submit(subflow_task, ctx.round);
                }

                // Create continuation task - it will read from the future when it runs
                if constexpr (TaskIndex + 1 < TaskPathType::task_count) {
                    // Pass the future as args - continuation will read from it
                    auto continuation_args = make_arg_pack(subflow_future);
                    auto* continuation_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        continuation_args,
                        ctx.current_task->reducer_ptr,  // Pass reducer to continuation
                        this->future_ptr,
                        ctx.current_task->carry_ptr,  // Pass carry_ptr to continuation
                        ctx.current_task->parent_reducer_ptr,  // Pass parent reducer
                        ctx.is_first
                    );

                    andes_assert(continuation_task != nullptr, "global_malloc returned nullptr for SUBFLOW continuation (parent TaskIndex=", TaskIndex, "); allocator likely exhausted\n");

                    ctx.executor->defer(continuation_task);

                } else {
                    // SUBFLOW is last in the outer chain. Chain subflow_future to the
                    // outer future so the inner subflow's final run() propagates the
                    // result and then eagerly frees subflow_future (flow_managed +
                    // chained_future != nullptr triggers the free in run()).
                    if (this->future_ptr != nullptr) {
                        subflow_future->chained_future = this->future_ptr;
                    }
                    // Let set() decrement the outer reducer when the inner subflow finishes.
                    subflow_future->parent_reducer = ctx.current_task->reducer_ptr;
                    // Decrement the grandparent reducer now (mirrors DEVICE_SUBFLOW).
                    if (this->parent_reducer_ptr != nullptr) {
                        atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
                    }
                }
                
                // Mark filter_passed=false so current task doesn't create continuation
                ctx.filter_passed = false;
                
                // Return default-constructed result type for type deduction
                return make_default_for_type_deduction<subflow_result_type>();
            }
            else if constexpr (holder.operation == operator_type::DEVICE_SUBFLOW) {
                // DEVICE_SUBFLOW: Call user functor which returns DeviceFuture*
                static_assert(Index + 1 >= num_holders,
                             "DEVICE_SUBFLOW must be the last operation in a fused group");
                
                auto* device_future = apply_holder(holder, current_args, ctx);
                device_future->flow_managed = true;
                
                // Attach parent reducer to the future so it decrements pending_defers
                // when the device flow writes its result (in DeviceFuture::set())
                if (ctx.current_task->reducer_ptr != nullptr) {
                    atomicAdd(&ctx.current_task->reducer_ptr->pending_defers, 1);
                    device_future->parent_reducer = ctx.current_task->reducer_ptr;
                }
                
                // Continuation deferred until future is ready — mirrors SUBFLOW exactly
                if constexpr (TaskIndex + 1 < TaskPathType::task_count) {
                    auto continuation_args = make_arg_pack(device_future);
                    auto* continuation_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        continuation_args,
                        ctx.current_task->reducer_ptr,
                        this->future_ptr,
                        ctx.current_task->carry_ptr,
                        ctx.current_task->parent_reducer_ptr,
                        ctx.is_first
                    );
                    andes_assert(continuation_task != nullptr, "global_malloc returned nullptr for DEVICE_SUBFLOW continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                    ctx.executor->defer(continuation_task);
                } else {
                    // Last task in flow — chain device_future to output future so
                    // when the device work completes, the result propagates up
                    if (this->future_ptr != nullptr) {
                        device_future->chained_future = this->future_ptr;
                    }
                    if (this->parent_reducer_ptr != nullptr) {
                        atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
                    }
                }
                
                ctx.filter_passed = false;
                
                using future_type = decltype(device_future);
                return make_default_for_type_deduction<CudaTuple<future_type>>();
            }
            else if constexpr (holder.operation == operator_type::WHILE_CONDITION) {
                // WHILE_CONDITION: Evaluate condition and decide whether to continue loop
                // This is its own task, WHILE_BODY is the next task
                bool continue_loop = apply_holder(holder, current_args, ctx);
                
                if (continue_loop) {
                    // Continue to WHILE_BODY (next task, TaskIndex + 1)
                    // Create continuation task normally - the run() method will handle it
                    ctx.filter_passed = true;
                    return current_args;
                } else {
                    // Skip WHILE_BODY and jump to the task after it (TaskIndex + 2)
                    if constexpr (TaskIndex + 2 < TaskPathType::task_count) {
                        // Create task for after the loop
                        auto* skip_task = task_path_ptr->template createNextTask<TaskIndex + 2, InitialArgsTuple>(
                            current_args,
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.is_first
                        );
                        andes_assert(skip_task != nullptr, "global_malloc returned nullptr for WHILE_CONDITION skip task (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->submit(skip_task, ctx.round);
                    } else if (this->future_ptr != nullptr) {
                        // Loop is last task - manually set the future
                        // Unwrap any DeviceFutures in current_args
                        auto unwrapped_result = current_args.unwrap_all();
                        
                        // Now set the future with the unwrapped result
                        using ResultTuple = decltype(unwrapped_result);
                        using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                        auto* future = reinterpret_cast<typename std::remove_pointer<FutureType>::type*>(this->future_ptr);
                        future->set(unwrapped_result);
                    }
                    // Don't create normal continuation
                    ctx.filter_passed = false;
                    return current_args;
                }
            }
            else if constexpr (holder.operation == operator_type::WHILE_BODY) {
                // WHILE_BODY: Execute the subflow, then re-enqueue the condition
                // WHILE_CONDITION is the previous task (TaskIndex - 1)
                static_assert(TaskIndex > 0, "WHILE_BODY must come after WHILE_CONDITION (TaskIndex > 0)");
                
                auto* subflow_taskpath = holder.device_taskpath;
                subflow_taskpath->set_executor(ctx.executor, ctx.round);
                
                // Compute the subflow's result type - use ExtractArgsForWhileBody to unwrap futures
                using args_tuple_type = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                using subflow_result_type = typename ExtractArgsForWhileBody<args_tuple_type>::template apply<std::decay_t<decltype(holder)>, decltype(ctx)>;
                
                // Allocate DeviceFuture for subflow result
                using FutureType = typename TupleToDeviceFuture<subflow_result_type>::type;
                using FutureValueType = typename std::remove_pointer<FutureType>::type;
                void* future_mem = andes::global_malloc(sizeof(FutureValueType));
                auto* subflow_future = reinterpret_cast<FutureValueType*>(future_mem);
                memset(subflow_future, 0, sizeof(FutureValueType));
                subflow_future->ready = false;
                subflow_future->flow_managed = true;
                subflow_future->fw_slot = andes::register_framework_alloc(future_mem);

                // Create the subflow task
                using ArgsTuple = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                
                // CRITICAL: Use unwrapped type for template parameter
                // At runtime, resolve_args will unwrap futures from the ArgPack
                // But the type system must see the unwrapped type to analyze the subflow correctly
                using UnwrappedArgsTuple = typename SimpleUnwrapTuple<ArgsTuple>::type;
                
                auto* subflow_task = subflow_taskpath->template createNextTask<0, UnwrappedArgsTuple>(
                    current_args,  // ArgPack - resolve_args will unwrap at runtime
                    DIMS<1>(1),
                    nullptr,
                    subflow_future,
                    nullptr,  // Subflows don't inherit carry_ptr from parent
                    ctx.current_task->reducer_ptr,  // Pass current reducer as parent
                    true  // Subflow starts fresh
                );
                andes_assert(subflow_task != nullptr, "global_malloc returned nullptr for WHILE_BODY subflow task (parent TaskIndex=", TaskIndex, "); allocator likely exhausted\n");

                // Run while-body Group 0 inline when it is single-thread AND only
                // contains inline-safe holders (BUILD_METADATA / FOR_EACH).  Same
                // ctx.shared_allocator reuse pattern as SUBFLOW; the
                // ctx.filter_passed = false below this block keeps that reuse safe by
                // ensuring no parent holder allocates after the inline child runs.  Do
                // NOT remove that filter_passed=false without re-auditing this invariant.
                using WhileBodyTP = typename std::decay_t<decltype(holder)>::TaskPathType_t;
                if constexpr (WhileBodyTP::first_group_inline_safe) {
                    subflow_task->run(ctx.shared_allocator, ctx.round, 0, 0);
                    andes::global_free(subflow_task);
                } else {
                    ctx.executor->submit(subflow_task, ctx.round);
                }

                // Create task to re-check condition (TaskIndex - 1 = WHILE_CONDITION task)
                // The condition task will read from the subflow future
                // Use unwrapped type here too - resolve_args will unwrap the future at runtime
                using ConditionArgsTuple = typename SimpleUnwrapTuple<CudaTuple<FutureType>>::type;
                auto condition_args = make_arg_pack(subflow_future);
                // CRITICAL: Use InitialArgsTuple (the flow's original submit args), not ConditionArgsTuple
                // ConditionArgsTuple is just the runtime args (the future), but InitialArgsTuple is needed
                // for type determination of the entire flow
                auto* condition_task = task_path_ptr->template createNextTask<TaskIndex - 1, InitialArgsTuple>(
                    condition_args,  // ArgPack with future - resolve_args will unwrap
                    ctx.current_task->reducer_ptr,  // Pass reducer to condition re-check
                    this->future_ptr,
                    ctx.current_task->carry_ptr,  // Pass carry_ptr to loop back
                    ctx.current_task->parent_reducer_ptr,  // Pass parent reducer
                    ctx.is_first
                );
                andes_assert(condition_task != nullptr, "global_malloc returned nullptr for WHILE_BODY condition re-check task (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                
                // If this task has a reducer, increment pending_defers
                if (ctx.current_task->reducer_ptr != nullptr) {
                    atomicAdd(&ctx.current_task->reducer_ptr->pending_defers, 1);
                }
                
                ctx.executor->defer(condition_task);
                
                // Mark filter_passed=false so current task doesn't create continuation
                ctx.filter_passed = false;
                
                return current_args;
            }
            else if constexpr (holder.operation == operator_type::FOR_EACH) {
                // FOR_EACH always spawns a multi-threaded task for the next group
                static_assert(TaskIndex + 1 < TaskPathType::task_count, 
                             "FOR_EACH must not be the last operation in a flow");
                
                // Get dims from the holder
                auto dims = apply_holder(holder, current_args, ctx);
                uint64_t total_size = dims.get_size();

                if constexpr (!holder.may_be_empty) {
                    andes_assert(total_size != 0, "for_each returned 0 dimensions without .may_be_empty() annotation\n");
                }

                if (total_size != 0){

                    // Create next task with the dims (N_DIMS deduced from dims)
                    auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        current_args, dims, ctx.current_task->reducer_ptr, ctx.current_task->future_ptr, ctx.current_task->carry_ptr, ctx.current_task->parent_reducer_ptr, ctx.is_first);
                    next_task->n_threads_in_task = total_size;

                    // Ensure task is fully initialized before submitting
                    __threadfence();

                    andes_assert(ctx.executor != nullptr, "executor is null before submit in for_each! TaskIndex=", TaskIndex, " this=", (void*)this, " task_path_ptr=", (void*)task_path_ptr, "\n");

                    // Submit the task to next round so it gets executed
                    ctx.executor->submit(next_task, ctx.round);

                }

                // Always stop current chain - for_each is a terminal point
                // whether it spawns work or not
                ctx.filter_passed = false;

                return current_args;
            }
            else if constexpr (holder.operation == operator_type::SPAWN_TABLE_INIT) {
                // SPAWN_TABLE_INIT: deduce capacity from metadata base, spawn init tasks
                static_assert(TaskIndex + 1 < TaskPathType::task_count, 
                             "SPAWN_TABLE_INIT must not be the last operation in a flow");
                
                auto* meta = static_cast<AggregateByKeyMetadataBase*>(ctx.current_task->reducer_ptr);
                auto dims = DIMS<1>(meta->capacity);
                uint64_t total_size = dims.get_size();

                if (total_size != 0){
                    auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        current_args, dims, ctx.current_task->reducer_ptr, ctx.current_task->future_ptr, ctx.current_task->carry_ptr, ctx.current_task->parent_reducer_ptr, ctx.is_first);
                    next_task->n_threads_in_task = total_size;

                    __threadfence();
                    ctx.executor->submit(next_task, ctx.round);
                    ctx.filter_passed = false;
                }

                return current_args;
            }
            else if constexpr (holder.operation == operator_type::SET_TABLE_SIZE) {
                // SET_TABLE_SIZE: Call lambda to get capacity, allocate metadata, and store it
                auto dims_result = current_args.apply_with_context(holder.lambda, ctx);
                uint64_t capacity = dims_result.dimensions[0];
                
                printf("SET_TABLE_SIZE: tid=%llu capacity=%llu\n", ctx.get_task_id(), capacity);
                
                // Allocate and store capacity metadata
                void* meta_mem = andes::global_malloc(sizeof(TableCapacityMetadata));
                auto* meta = new(meta_mem) TableCapacityMetadata(capacity);
                ctx.current_task->reducer_ptr = meta;
                
                printf("SET_TABLE_SIZE: tid=%llu stored metadata at %p\n", ctx.get_task_id(), meta);
                
                // Pass through args unchanged
                return current_args;
            }
            else if constexpr (holder.operation == operator_type::CARRY) {
                // CARRY: Apply holder to get nested tuple, store carried data in carry_ptr
                auto result = current_args.apply_with_context(holder.lambda, ctx);
                
                // result is CudaTuple<CudaTuple<CarriedTypes...>, CudaTuple<Args...>>
                auto carried_data = result.template get<0>();  // CudaTuple<CarriedTypes...>
                auto passthrough_args = result.template get<1>();  // CudaTuple<Args...>
                
                // Store carried data in carry_ptr (only once per task)
                if (ctx.get_task_id() == 0) {
                    using carry_tuple_type = decltype(carried_data);
                    void* carry_mem = andes::global_malloc(sizeof(carry_tuple_type));
                    auto* carry_ptr_typed = new(carry_mem) carry_tuple_type(carried_data);
                    ctx.current_task->carry_ptr = carry_ptr_typed;
                }
                
                // Convert passthrough CudaTuple to ArgPack and continue to next holder
                auto next_args = tuple_to_argpack(passthrough_args);
                return execute_chain<Index + 1>(next_args, ctx);
            }
            else if constexpr (holder.operation == operator_type::READD) {
                auto* carry_data = static_cast<carried_type*>(ctx.current_task->carry_ptr);
                auto as_argpack = ensure_argpack(current_args);
                auto next_args = concat_argpack_tuple(as_argpack, *carry_data);
                andes::global_free(carry_data);
                ctx.current_task->carry_ptr = nullptr;
                return execute_chain<Index + 1>(next_args, ctx);
            }
            else if constexpr (holder.operation == operator_type::BUILD_METADATA) {
                // BUILD_METADATA: allocate reducer/vector for upcoming REDUCE/AGGREGATE operation
                
                if constexpr (holder.meta_type == metadata_type::REDUCE) {
                    // Find the REDUCE holder in the FULL flow (before fusion)
                    // BUILD_METADATA and REDUCE may be in different fused groups
                    using injected_chain_type = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                    using full_holder_chain = typename ConvertTupleToHolderChain<injected_chain_type>::type;
                    
                    // Find REDUCE in the full chain (search from current index forward)
                    constexpr size_t reduce_index = FindReduceIndex<full_holder_chain, Index, full_holder_chain::num_holders>::value;
                    static_assert(reduce_index < full_holder_chain::num_holders, "REDUCE not found in flow");
                    
                    // Get the reduce holder type
                    using reduce_holder_type = typename full_holder_chain::template holder_at<reduce_index>;
                    using reducer_type = std::decay_t<decltype(reduce_holder_type::lambda)>;
                    
                    // Allocate and construct reducer
                    void* mem = andes::global_malloc(sizeof(ReducerMetadata<reducer_type>));
                    auto* meta = new(mem) ReducerMetadata<reducer_type>(reducer_type{});
                    meta->guaranteed_first = holder.guaranteed_first;
                    meta->chained_free_ptr = ctx.current_task->reducer_ptr;
                    ctx.current_task->reducer_ptr = meta;
                } else if constexpr (holder.meta_type == metadata_type::AGGREGATE) {
                    // Use pre-computed type information from FlowTask
                    constexpr size_t aggregate_index = holder.source_index;
                    
                    // Get input args for this aggregate from pre-computed type pairs
                    using aggregate_input_args = typename GetInputTypesAt<flow_type_pairs, aggregate_index>::type;
                    
                    // Get the aggregate holder from original flow
                    using original_flow_tuple = typename std::remove_reference_t<TaskPathType>::flow_chain_type;
                    using original_flow_type = typename ConvertTupleToHolderChain<original_flow_tuple>::type;
                    using aggregate_holder_type = typename original_flow_type::template holder_at<aggregate_index>;
                    using result_type = typename ApplyArgsToHolderWithContext<aggregate_holder_type, DummyContext, aggregate_input_args>::type;
                    
                    // Allocate ConcurrentVector
                    void* vec_mem = andes::global_malloc(sizeof(ConcurrentVector<result_type>));
                    auto* vec = new(vec_mem) ConcurrentVector<result_type>();
                    vec->init();
                    
                    // Wrap in AggregateMetadata
                    void* meta_mem = andes::global_malloc(sizeof(AggregateMetadata<result_type>));
                    auto* meta = new(meta_mem) AggregateMetadata<result_type>(vec);
                    meta->guaranteed_first = holder.guaranteed_first;
                    ctx.current_task->reducer_ptr = meta;
                } else if constexpr (holder.meta_type == metadata_type::CLOSE) {
                    // Use pre-computed type information from FlowTask
                    constexpr size_t close_index = holder.source_index;
                    
                    // Get input args for close operation
                    using close_input_args = typename GetInputTypesAt<flow_type_pairs, close_index>::type;
                    
                    // Close stores the input args directly (identity)
                    using close_stored_type = close_input_args;
                    
                    // Allocate CloseMetadata
                    void* close_meta_mem = andes::global_malloc(sizeof(CloseMetadata<close_stored_type>));
                    auto* close_meta = new(close_meta_mem) CloseMetadata<close_stored_type>();
                    close_meta->guaranteed_first = holder.guaranteed_first;
                    ctx.current_task->reducer_ptr = close_meta;
                } else if constexpr (holder.meta_type == metadata_type::AGGREGATE_BY_KEY) {
                    // Read capacity from the TableCapacityMetadata set by set_table_size
                    auto* capacity_meta = reinterpret_cast<TableCapacityMetadata*>(ctx.current_task->reducer_ptr);
                    
                    printf("AGGREGATE_BY_KEY BUILD_METADATA: tid=%llu capacity_meta=%p\n", ctx.get_task_id(), capacity_meta);
                    
                    uint64_t capacity = capacity_meta->capacity;
                    
                    printf("AGGREGATE_BY_KEY BUILD_METADATA: tid=%llu capacity=%llu\n", ctx.get_task_id(), capacity);
                    
                    // Free the capacity metadata
                    andes::global_free(capacity_meta);
                    
                    // Use pre-computed type information from FlowTask
                    constexpr size_t aggregate_by_key_index = holder.source_index;
                    
                    // Get input args for this aggregate_by_key from pre-computed type pairs
                    using aggregate_by_key_input_args = typename GetInputTypesAt<flow_type_pairs, aggregate_by_key_index>::type;
                    
                    // Get the aggregate_by_key holder from original flow
                    using original_flow_tuple = typename std::remove_reference_t<TaskPathType>::flow_chain_type;
                    using original_flow_type = typename ConvertTupleToHolderChain<original_flow_tuple>::type;
                    using aggregate_by_key_holder_type = typename original_flow_type::template holder_at<aggregate_by_key_index>;
                    using abk_result_type = typename ApplyArgsToHolderWithContext<aggregate_by_key_holder_type, DummyContext, aggregate_by_key_input_args>::type;
                    
                    // Extract Key and Value types from result (CudaTuple<Key, Value>)
                    using abk_key_type = std::decay_t<decltype(std::declval<abk_result_type>().template get<0>())>;
                    using abk_value_type = std::decay_t<decltype(std::declval<abk_result_type>().template get<1>())>;
                    using abk_metadata_type = AggregateByKeyMetadata<abk_key_type, abk_value_type>;
                    using abk_table_type = typename abk_metadata_type::table_type;
                    
                    // Allocate custom hash table structure
                    abk_table_type* table = abk_table_type::create(capacity, 42);
                    
                    // Wrap in AggregateByKeyMetadata (table will be initialized by injected flow)
                    void* abk_meta_mem = andes::global_malloc(sizeof(abk_metadata_type));
                    auto* abk_meta = new(abk_meta_mem) abk_metadata_type(table, table->capacity);
                    abk_meta->guaranteed_first = holder.guaranteed_first;
                    ctx.current_task->reducer_ptr = abk_meta;
                }
                // Pass through arguments unchanged
                return execute_chain<Index + 1>(current_args, ctx);
            }
            else if constexpr (holder.operation == operator_type::REDUCE) {
                // REDUCE must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "REDUCE must be the last operation in a fused group");
                
                // Get reducer from task
                using reducer_type = std::decay_t<decltype(holder.lambda)>;
                
                // Check that reducer has default_value() method
                static_assert(task_detail::has_default_value<reducer_type>::value,
                    "\n\n"
                    "\033[1;31m"
                    "================================================================================\n"
                    "ERROR: Reducer must have a static default_value() method.\n"
                    "================================================================================\033[0m\n"
                    "\n"
                    "Your reducer needs to provide a default/identity value for initialization.\n"
                    "\n"
                    "\033[1;32mEXAMPLE:\033[0m\n"
                    "  struct SumReducer {\n"
                    "    int sum = 0;\n"
                    "    \n"
                    "    template<typename Context>\n"
                    "    __device__ int operator()(Context& ctx, int value) {\n"
                    "      return atomicAdd(&sum, value);\n"
                    "    }\n"
                    "    \n"
                    "    __device__ int get_result() const { return sum; }\n"
                    "    \n"
                    "    \033[1;33m// Required: default/identity value\033[0m\n"
                    "    __device__ static int default_value() { return 0; }\n"
                    "  };\n"
                    "\n"
                    "================================================================================\n"
                );
                
                auto* meta = static_cast<ReducerMetadata<reducer_type>*>(ctx.current_task->reducer_ptr);
                auto& reducer = meta->reducer;
                
                // Only one thread per block should reduce
                if (ctx.get_block_rank() == 0) {
                    auto old_value = current_args.apply_with_context(reducer, ctx);

                    // Determine which thread spawns the EXTRACT continuation.
                    // Exactly one thread per task must call try_finalize() OR
                    // pass the value-compare gate, otherwise the future stays
                    // unset and finalize_all() flips it to skipped — the caller
                    // silently sees zero-init (andes_fuzz bugs #8 and #11).
                    //
                    // The value-compare is an optimisation: "the unique thread
                    // whose accumulate() returned the accumulator's pre-add
                    // identity is the first writer, so only it needs to call
                    // the atomicCAS-based try_finalize()." It's safe for
                    // value_types we can decompose to a single discriminator —
                    // built-in scalars (the value IS its own first field), and
                    // CudaTuple (extract get<0>() via first_field_of). For
                    // those types every other thread short-circuits cheaply.
                    //
                    // For an OPAQUE USER STRUCT (e.g. Pair{int a, int b}) the
                    // optimisation is unsafe: when accumulate() does N
                    // independent atomicAdds, N different threads each "win"
                    // one field's atomic. first_field_of() can't decompose the
                    // struct, so it falls back to whole-value compare — and
                    // NO thread sees the full identity. Result: race-window
                    // produces a skipped future (bug #8) or a stale-looking
                    // wrong sum if the EXTRACT chain runs from the wrong code
                    // path (bug #11).
                    //
                    // Fix: when we can't decompose the value type, drop the
                    // value-compare and have every block-rank-0 thread call
                    // try_finalize() unconditionally. atomicCAS guarantees a
                    // unique winner regardless of accumulate's per-field
                    // race. Cost: one extra atomicCAS per block-rank-0 thread
                    // per task (typically 32-256, negligible next to the
                    // existing accumulator atomics).
                    bool should_finalize;
                    if (meta->guaranteed_first) {
                        should_finalize = ctx.is_first;
                    } else {
                        using old_t = std::decay_t<decltype(old_value)>;
                        if constexpr (is_first_field_decomposable_v<old_t>) {
                            // Fast path: pick a single scalar discriminator
                            // via first_field_of (CudaTuple get<0>, scalar
                            // identity, or aggregate structured-binding).
                            // Exactly one thread sees first_field == identity,
                            // so try_finalize() is only paid once.
                            const auto old_first    = first_field_of(old_value);
                            const auto default_first = first_field_of(reducer_type::default_value());
                            should_finalize = (old_first == default_first) && reducer.try_finalize();
                        } else {
                            // Slow path: opaque non-aggregate (>8 fields, or
                            // a non-aggregate class type). Rely on the
                            // atomicCAS in try_finalize() for unique-writer
                            // guarantee. Costs one atomicCAS per block-rank-0
                            // thread per task.
                            should_finalize = reducer.try_finalize();
                        }
                    }
                    
                    if (should_finalize) {
                        auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            current_args,
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            meta->guaranteed_first
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for REDUCE continuation (EXTRACT_REDUCER_RESULT, TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                }
                ctx.filter_passed = false;
                
                // REDUCE returns empty - result extracted by EXTRACT_REDUCER_RESULT
                return make_arg_pack();
            }
            else if constexpr (holder.operation == operator_type::AGGREGATE) {
                // AGGREGATE must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "AGGREGATE must be the last operation in a fused group");
                
                // All threads execute the aggregate lambda
                auto result = current_args.apply_with_context(holder.lambda, ctx);
                using result_type = std::decay_t<decltype(result)>;
                
                // Check if result is a LocalVector pointer (shared)
                if constexpr (is_local_vector_ptr<result_type>::value) {
                    // LocalVector pointer case - shared vector from context
                    using element_type = typename local_vector_ptr_element_type<result_type>::type;
                    auto* meta = reinterpret_cast<AggregateMetadata<element_type>*>(ctx.current_task->reducer_ptr);
                    auto* vec = meta->vector;
                    
                    auto block = ctx.get_block_team();
                    
                    // Cooperatively push elements with block stride
                    for (size_t i = ctx.get_block_rank(); i < result->size(); i += BlockSize) {
                        vec->push_back((*result)[i]);
                    }
                    block.sync();  // Ensure all threads finish pushing
                    
                    // Thread 0 releases the shared LocalVector
                    if (ctx.get_block_rank() == 0) {
                        result->release();
                    }
                    
                    // Only one thread should spawn the next task
                    bool should_finalize = meta->guaranteed_first ? ctx.is_first : vec->try_finalize();
                    if (should_finalize) {
                        auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            make_arg_pack(vec),
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            meta->guaranteed_first
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for AGGREGATE continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                    ctx.filter_passed = false;
                    
                    return make_arg_pack(vec);
                }
                // Check if result is a LocalVector (by value - old API)
                else if constexpr (is_local_vector<result_type>::value) {
                    // LocalVector by value is not safe with BlockSize > 1
                    static_assert(BlockSize == 1, 
                        "\n\n"
                        "\033[1;31m"
                        "================================================================================\n"
                        "ERROR: LocalVector by value is not supported with BlockSize > 1.\n"
                        "================================================================================\033[0m\n"
                        "\n"
                        "When using aggregate with BlockSize > 1, you must use the shared API:\n"
                        "\n"
                        "\033[32m// CORRECT:\033[0m\n"
                        "  auto* vec = ctx.template get_shared_vector<int>(capacity);\n"
                        "  // ... populate vec ...\n"
                        "  return vec;  // Return pointer\n"
                        "\n"
                        "\033[31m// WRONG:\033[0m\n"
                        "  LocalVector<int> vec;  // By value - not safe with blocks\n"
                        "  return vec;\n"
                        "\n"
                        "================================================================================\n"
                    );
                    
                    // LocalVector case - bulk append all elements
                    using element_type = typename result_type::value_type;
                    auto* meta = reinterpret_cast<AggregateMetadata<element_type>*>(ctx.current_task->reducer_ptr);
                    auto* vec = meta->vector;
                    
                    // Single thread - push all elements
                    for (size_t i = 0; i < result.size(); i++) {
                        vec->push_back(result[i]);
                    }

                    result.release();
                    
                    // Only one thread should spawn the next task
                    bool should_finalize = meta->guaranteed_first ? ctx.is_first : vec->try_finalize();
                    if (should_finalize) {
                        auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            make_arg_pack(vec),
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.is_first
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for AGGREGATE continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                    ctx.filter_passed = false;
                    
                    return make_arg_pack(vec);
                } else {
                    // Regular aggregate - single value
                    auto* meta = reinterpret_cast<AggregateMetadata<result_type>*>(ctx.current_task->reducer_ptr);
                    auto* vec = meta->vector;
                    vec->push_back(result);
                    
                    // Only one thread should spawn the next task
                    bool should_finalize = meta->guaranteed_first ? ctx.is_first : vec->try_finalize();
                    if (should_finalize) {
                        auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            make_arg_pack(vec),
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.is_first
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for AGGREGATE continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                    ctx.filter_passed = false;
                    
                    return make_arg_pack(vec);
                }
            }
            else if constexpr (holder.operation == operator_type::AGGREGATE_BY_KEY) {
                // AGGREGATE_BY_KEY must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "AGGREGATE_BY_KEY must be the last operation in a fused group");
                
                // Execute the lambda to get key-value pair(s)
                auto result = current_args.apply_with_context(holder.lambda, ctx);
                using result_type = std::decay_t<decltype(result)>;
                
                // Check if result is LocalVector pointer (cooperative insertion)
                if constexpr (is_local_vector_ptr<result_type>::value) {
                    // Extract Key and Value types from LocalVector<CudaTuple<Key, Value>>*
                    using kv_tuple = typename local_vector_ptr_element_type<result_type>::type;
                    using key_type = typename std::tuple_element<0, typename kv_tuple::tuple_type>::type;
                    using value_type = typename std::tuple_element<1, typename kv_tuple::tuple_type>::type;
                    
                    auto* meta = reinterpret_cast<AggregateByKeyMetadata<key_type, value_type>*>(ctx.current_task->reducer_ptr);
                    auto block = ctx.get_block_team();
                    
                    // Cooperatively insert key-value pairs with block stride
                    for (size_t i = ctx.get_block_rank(); i < result->size(); i += BlockSize) {
                        auto kv = (*result)[i];
                        auto key = get<0>(kv);
                        auto value = get<1>(kv);
                        
                        meta->get_table()->insert_or_append(key, value);
                    }
                    block.sync();
                    
                    // Thread 0 releases the shared LocalVector
                    if (ctx.get_block_rank() == 0) {
                        result->release();
                    }
                    
                    // Only one thread spawns continuation
                    bool should_finalize = meta->guaranteed_first ? ctx.is_first : meta->try_finalize(this->n_threads_in_task);
                    if (should_finalize) {
                        auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            make_arg_pack(meta->get_table()),
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.is_first
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for AGGREGATE_BY_KEY continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                    ctx.filter_passed = false;
                    
                    return make_arg_pack(meta->get_table());
                } else {
                    // Single key-value pair insertion
                    using key_type = std::decay_t<decltype(std::declval<result_type>().template get<0>())>;
                    using value_type = std::decay_t<decltype(std::declval<result_type>().template get<1>())>;
                    
                    auto* meta = reinterpret_cast<AggregateByKeyMetadata<key_type, value_type>*>(ctx.current_task->reducer_ptr);
                    
                    auto key = result.template get<0>();
                    auto value = result.template get<1>();
                    
                    meta->get_table()->insert_or_append(key, value);
                    
                    // Only one thread spawns continuation
                    bool should_finalize = meta->guaranteed_first ? ctx.is_first : meta->try_finalize(this->n_threads_in_task);
                    if (should_finalize) {
                        auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            make_arg_pack(meta->get_table()),
                            this->reducer_ptr,
                            this->future_ptr,
                            this->carry_ptr,
                            this->parent_reducer_ptr,
                            ctx.is_first
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for AGGREGATE_BY_KEY continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                    ctx.filter_passed = false;
                    
                    return make_arg_pack(meta->get_table());
                }
            }
            else if constexpr (holder.operation == operator_type::CLOSE) {
                // CLOSE must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "CLOSE must be the last operation in a fused group");
                
                //printf("CLOSE: tid=%llu executing\n", ctx.get_task_id());
                
                // Get metadata with stored value type
                using stored_type = std::decay_t<decltype(current_args)>;
                auto* meta = reinterpret_cast<CloseMetadata<stored_type>*>(ctx.current_task->reducer_ptr);
                
                // Determine if this thread wins finalization
                bool is_winner;
                if (meta->guaranteed_first) {
                    is_winner = ctx.is_first;
                } else if constexpr (std::decay_t<decltype(holder)>::block_size > 1) {
                    is_winner = (threadIdx.x == 0) && meta->try_finalize();
                } else {
                    is_winner = meta->try_finalize();
                }
                
                if (is_winner) {
                    new (&meta->get_stored_value()) stored_type(current_args);
                    
                    auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        meta->get_stored_value(),
                        this->reducer_ptr,
                        this->future_ptr,
                        this->carry_ptr,
                        this->parent_reducer_ptr,
                        ctx.is_first
                    );
                    andes_assert(next_task != nullptr, "global_malloc returned nullptr for CLOSE continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                    ctx.executor->defer(next_task);
                }
                ctx.filter_passed = false;
                
                return meta->get_stored_value();
            }
            else if constexpr (holder.operation == operator_type::EXTRACT_REDUCER_RESULT) {
                // Extract result from reducer
                auto result = apply_holder(holder, current_args, ctx);
                auto result_pack = tuple_to_argpack(result);
                return execute_chain<Index + 1>(result_pack, ctx);
            } 
            else {
                // Other operations - apply and continue with result
                auto result = apply_holder(holder, current_args, ctx);
                
                // Convert result to ArgPack if it's a CudaTuple
                if constexpr (std::is_same_v<decltype(result), decltype(current_args)>) {
                    // Result is already an ArgPack
                    return execute_chain<Index + 1>(result, ctx);
                } else {
                    // Result is a CudaTuple, convert to ArgPack
                    auto result_pack = tuple_to_argpack(result);
                    return execute_chain<Index + 1>(result_pack, ctx);
                }
            }
        }
    }
    
    template<typename Holder, typename CurrentArgPack, typename Context>
    __device__ auto apply_holder(Holder& holder, CurrentArgPack& args, Context& ctx) {
        if constexpr (Holder::operation == operator_type::BUILD_METADATA) {
            // metadata_builder_holder is itself callable
            return args.apply_with_context(holder, ctx);
        } else if constexpr (Holder::operation == operator_type::EXTRACT_REDUCER_RESULT) {
            // extract_reducer_result_holder is itself callable
            return holder(ctx);
        } else if constexpr (Holder::operation == operator_type::AGGREGATE_PASSTHROUGH) {
            // aggregate_passthrough_holder is itself callable
            return args.apply_with_context(holder, ctx);
        } else if constexpr (Holder::operation == operator_type::CLOSE_PASSTHROUGH) {
            // close_passthrough_holder is itself callable
            return args.apply_with_context(holder, ctx);
        } else if constexpr (Holder::operation == operator_type::SUBFLOW) {
            // SUBFLOW: Never actually executed - handled in execute_chain
            // Use ComputeHolderOutput to get the correct result type
            using args_tuple_type = typename std::decay_t<decltype(args)>::as_tuple_type;
            using result_type = typename ExtractArgsForSubflow<args_tuple_type>::template apply<Holder, decltype(ctx)>;
            // Return default-constructed result for type deduction only
            return make_default_for_type_deduction<result_type>();
        } else if constexpr (Holder::operation == operator_type::WHILE_CONDITION) {
            // WHILE_CONDITION: Apply the condition functor
            return args.apply_with_context(holder.condition, ctx);
        } else if constexpr (Holder::operation == operator_type::WHILE_BODY) {
            // WHILE_BODY: Never actually executed - handled in execute_chain
            using args_tuple_type = typename std::decay_t<decltype(args)>::as_tuple_type;
            using result_type = typename ExtractArgsForSubflow<args_tuple_type>::template apply<Holder, decltype(ctx)>;
            return make_default_for_type_deduction<result_type>();
        } else if constexpr (Holder::operation == operator_type::SET_TABLE_SIZE) {
            // SET_TABLE_SIZE: Call lambda and return args unchanged
            return args.apply_with_context(holder.lambda, ctx);
        } else if constexpr (requires { holder.lambda; }) {
            // Holders with lambda member
            return args.apply_with_context(holder.lambda, ctx);
        } else {
            // Holders with operator() directly (e.g., spawn_table_init_holder)
            return args.apply_with_context(holder, ctx);
        }
    }
    // Helper to unwrap DeviceFuture types
    template<typename T>
    struct UnwrapIfFuture {
        using type = T;
    };
    
    template<typename... Ts>
    struct UnwrapIfFuture<DeviceFuture<Ts...>*> {
        using type = CudaTuple<Ts...>;
    };
    
    // Helper to unwrap all types in a tuple
    template<typename... Ts>
    struct UnwrapTupleTypes;
    
    template<typename... Ts>
    struct UnwrapTupleTypes<CudaTuple<Ts...>> {
        // For now, just pass through - proper implementation would unwrap each type
        using type = CudaTuple<Ts...>;
    };
    
    // Helper to unpack tuple args for SUBFLOW
    template<typename ArgsTuple>
    struct ExtractArgsForSubflow;
    
    template<typename... ArgTypes>
    struct ExtractArgsForSubflow<CudaTuple<ArgTypes...>> {
        template<typename Holder, typename Context>
        using apply = typename ComputeHolderOutput<Holder, Context, ArgTypes...>::type;
    };
    
    // Specialization for WHILE_BODY - unwrap futures before passing to subflow
    template<typename ArgsTuple>
    struct ExtractArgsForWhileBody;
    
    template<typename... ArgTypes>
    struct ExtractArgsForWhileBody<CudaTuple<ArgTypes...>> {
        // Unwrap each arg type individually
        template<typename T>
        struct Unwrap { using type = T; };
        
        template<typename T>
        struct Unwrap<DeviceFuture<T>*> { using type = T; };
        
        template<typename... Ts>
        struct Unwrap<DeviceFuture<Ts...>*> { using type = CudaTuple<Ts...>; };
        
        // Pass unwrapped types to ComputeHolderOutput
        template<typename Holder, typename Context>
        using apply = typename ComputeHolderOutput<Holder, Context, typename Unwrap<ArgTypes>::type...>::type;
    };
    
    // Helper to create default-constructed value for type deduction
    // This is never actually executed - only used for compile-time type inference
    
    // Specialization for ArgPack
    template<typename... PackArgs>
    __device__ static ArgPack<PackArgs...> make_default_for_type_deduction_impl(ArgPack<PackArgs...>*) {
        return make_default_argpack<PackArgs...>();
    }
    
    // Specialization for CudaTuple
    template<typename... TupleTypes>
    __device__ static CudaTuple<TupleTypes...> make_default_for_type_deduction_impl(CudaTuple<TupleTypes...>*) {
        return make_default_tuple<TupleTypes...>();
    }
    
    // Dispatcher
    template<typename ResultType>
    __device__ static ResultType make_default_for_type_deduction() {
        return make_default_for_type_deduction_impl(static_cast<ResultType*>(nullptr));
    }
};

} // namespace andes

#endif // andes_TASK_CUH
