// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file task.cuh
 * @brief GPU task implementation for flow execution
 * 
 * Implements FlowTask which executes fused operation chains on GPU.
 * Handles operation dispatch, metadata management, and result propagation.
 */

#ifndef andes_TASK_CUH
#include <andes/utils/flow_profile.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/pack_element.cuh>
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
#include <andes/utils/monad_traits.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/dummy_context.cuh>
#include <andes/utils/block_reduce.cuh>
#include <andes/utils/block_scan.cuh>
#include <andes/utils/warp_atomic.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/local_vector.cuh>
#include <andes/core/serial_fold.cuh>   // FoldCtx / fold_combine (Lever B recurse fold)
#include <andes/operations/for_each.cuh>
#include <andes/operations/reduce.cuh>
#include <andes/core/det_reduce_view.cuh>
#include <andes/core/det_reduce_join.cuh>
#include <andes/core/det_aggregate_view.cuh>
#include <andes/core/agg_phase1_join.cuh>
#include <andes/core/agg_phase2_join.cuh>
#include <andes/core/det_aggregate_join.cuh>
#include <andes/core/agg_phase3.cuh>
#include <andes/core/agg_phase3_join.cuh>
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
    // constexpr loop over the holders' operations: O(1) instantiation depth
    // (the previous find<Idx>() recursed once per holder).
    template<size_t... I>
    static constexpr size_t scan(std::index_sequence<I...>) {
        constexpr operator_type ops[] = {HolderChain::template holder_at<I>::operation..., operator_type{}};
        for (size_t k = StartIdx; k < NumHolders; ++k)
            if (ops[k] == Op) return k;
        return NumHolders;
    }
    static constexpr size_t value = scan(std::make_index_sequence<NumHolders>{});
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

/// Convenience alias for finding DETERMINISTIC_REDUCE operations
template<typename HolderChain, size_t StartIdx, size_t NumHolders>
using FindDeterministicReduceIndex = FindOperationIndex<operator_type::DETERMINISTIC_REDUCE, HolderChain, StartIdx, NumHolders>;

/// Convenience alias for finding DETERMINISTIC_AGGREGATE operations
template<typename HolderChain, size_t StartIdx, size_t NumHolders>
using FindDeterministicAggregateIndex = FindOperationIndex<operator_type::DETERMINISTIC_AGGREGATE, HolderChain, StartIdx, NumHolders>;

/// Convenience alias for finding CARRY operations
template<typename HolderChain, size_t StartIdx, size_t NumHolders>
using FindCarryIndex = FindOperationIndex<operator_type::CARRY, HolderChain, StartIdx, NumHolders>;

/// Is the closed range `[StartIdx, EndIdx]` of `HolderChain` made up entirely
/// of operations that never write a subtree slot of an upstream DetView?
///
/// "Simple" ops are the ones that pass values through without spawning a
/// nested DetView or starting a SubtreeChain:
///   TRANSFORM, FILTER, CARRY, READD, BUILD_METADATA, INIT_AGGREGATE_TABLE,
///   AGGREGATE_PASSTHROUGH, DETERMINISTIC_REDUCE (the terminal op itself).
/// Everything else — FOR_EACH, RECURSE, SUBFLOW/DEVICE_SUBFLOW, WHILE_*,
/// AGGREGATE, WAVE, FRONTIER, CLOSE — can either spawn a sub-DetView whose
/// fold lands in a subtree slot, or trigger a chain-merge into one.
///
/// Used at the FOR_EACH spawn site: when the segment from this FOR_EACH up
/// through the downstream DETERMINISTIC_REDUCE is simple, the new view's
/// children only ever write their body slot, so the view can be allocated
/// with slots_per_child=1 (halving slot memory + init traffic).
template<typename HolderChain, size_t StartIdx, size_t EndIdx>
struct SegmentIsSubtreeFree {
    template<size_t I>
    static constexpr bool holder_is_simple() {
        constexpr auto op = HolderChain::template holder_at<I>::operation;
        return op == operator_type::TRANSFORM
            || op == operator_type::FILTER
            || op == operator_type::CARRY
            || op == operator_type::READD
            || op == operator_type::BUILD_METADATA
            || op == operator_type::INIT_AGGREGATE_TABLE
            || op == operator_type::AGGREGATE_PASSTHROUGH
            || op == operator_type::DETERMINISTIC_REDUCE
            || op == operator_type::DETERMINISTIC_AGGREGATE;
    }
    template<size_t... Is>
    static constexpr bool check(std::index_sequence<Is...>) {
        return (holder_is_simple<StartIdx + Is>() && ...);
    }
    static constexpr bool value =
        (StartIdx <= EndIdx)
        && check(std::make_index_sequence<EndIdx - StartIdx + 1>{});
};

/// True iff any holder in [StartIdx, EndIdx] is a FILTER. Used by the
/// FOR_EACH spawn site (det_aggregate path) to decide whether the
/// "every-slot-written" zero-init-skip optimization is safe — when filter
/// can reject a leaf, that leaf's slot is never written and the view's
/// pre-zeroed sentinel (count=0 / default-value) is load-bearing.
template<typename HolderChain, size_t StartIdx, size_t EndIdx>
struct SegmentHasFilter {
    template<size_t I>
    static constexpr bool holder_is_filter() {
        return HolderChain::template holder_at<I>::operation == operator_type::FILTER;
    }
    template<size_t... Is>
    static constexpr bool check(std::index_sequence<Is...>) {
        return (holder_is_filter<StartIdx + Is>() || ...);
    }
    static constexpr bool value =
        (StartIdx <= EndIdx)
        && check(std::make_index_sequence<EndIdx - StartIdx + 1>{});
};

/// Permits simple ops, RECURSE, nested FOR_EACH, SUBFLOW / DEVICE_SUBFLOW,
/// and WHILE_LOOP between FOR_EACH and DETERMINISTIC_AGGREGATE. Used by
/// the Phase 3 gate; effectively any holder besides AGGREGATE / WAVE /
/// FRONTIER / CLOSE (which would terminate the aggregate segment).
template<typename HolderChain, size_t StartIdx, size_t EndIdx>
struct AggregateSegmentAllowed {
    template<size_t I>
    static constexpr bool holder_ok() {
        constexpr auto op = HolderChain::template holder_at<I>::operation;
        return op == operator_type::TRANSFORM
            || op == operator_type::FILTER
            || op == operator_type::CARRY
            || op == operator_type::READD
            || op == operator_type::BUILD_METADATA
            || op == operator_type::INIT_AGGREGATE_TABLE
            || op == operator_type::AGGREGATE_PASSTHROUGH
            || op == operator_type::DETERMINISTIC_REDUCE
            || op == operator_type::DETERMINISTIC_AGGREGATE
            || op == operator_type::RECURSE
            || op == operator_type::FOR_EACH
            || op == operator_type::SUBFLOW
            || op == operator_type::DEVICE_SUBFLOW
            || op == operator_type::WHILE_CONDITION
            || op == operator_type::WHILE_BODY;
    }
    template<size_t... Is>
    static constexpr bool check(std::index_sequence<Is...>) {
        return (holder_ok<StartIdx + Is>() && ...);
    }
    static constexpr bool value =
        (StartIdx <= EndIdx)
        && check(std::make_index_sequence<EndIdx - StartIdx + 1>{});
};

/// Whether a deterministic_aggregate chain matches the fused-dispatch
/// pattern: every holder in [0, DetAggIdx) is FOR_EACH (no intermediate
/// transforms), every FOR_EACH lambda opts in via `static_dims_type`,
/// and there's no recurse/while/subflow anywhere in the segment.
///
/// When this trait is true, the framework allocates one
/// `AggTreeNode<E, D>` (where D = number of FOR_EACHes between root and
/// DET_AGGREGATE) and dispatches a SINGLE task with
/// `n_threads_in_task = prod(static fanouts)`. No per-level AggNode
/// tree, no atomic cascade — leaves compute their absolute output
/// offset from their tid via the precomputed strides in AggTreeNode and
/// write directly into the flat data buffer.
///
/// Restrictive on purpose for the v1: no TRANSFORM / FILTER / CARRY /
/// READD between for_eaches. Most real chains will need those eventually;
/// the v1 scope is the Billion test (pure nested FOR_EACH followed by
/// DET_AGGREGATE).
template<typename HC, size_t DetAggIdx>
struct AggregateChainFusable {
    template<size_t I>
    static constexpr bool holder_is_static_for_each() {
        using H = typename HC::template holder_at<I>;
        if constexpr (H::operation != operator_type::FOR_EACH) {
            return false;
        } else {
            // BUILD_METADATA / INIT_AGGREGATE_TABLE etc. are not FOR_EACH;
            // they'd fail the above and disqualify the chain in v1.
            using lambda_t = std::decay_t<decltype(H::lambda)>;
            return has_static_dims_marker_v<lambda_t>;
        }
    }

    template<size_t... Is>
    static constexpr bool check(std::index_sequence<Is...>) {
        return (holder_is_static_for_each<Is>() && ...);
    }

    // DetAggIdx is the index of DETERMINISTIC_AGGREGATE itself; we
    // require holders [0, DetAggIdx) to all be static FOR_EACHes.
    static constexpr bool value =
        (DetAggIdx > 0) && check(std::make_index_sequence<DetAggIdx>{});
};

/// Compile-time count of FOR_EACH levels between root and DET_AGGREGATE
/// on a fusable chain. Equal to DetAggIdx when the chain is fusable
/// (every holder is FOR_EACH); 0 sentinel when not fusable.
template<typename HC, size_t DetAggIdx>
struct AggregateChainStaticDepth {
    static constexpr size_t value =
        AggregateChainFusable<HC, DetAggIdx>::value ? DetAggIdx : 0u;
};

/// Per-level static fanout: the prod-of-counts of the STATIC_DIMS<...>
/// returned by the FOR_EACH at holder index `Idx`. Caller must have
/// already verified that the holder at Idx is a FOR_EACH with an opted-in
/// static_dims_type (i.e. AggregateChainFusable<HC, ...>::value).
template<typename HC, size_t Idx>
struct ForEachStaticFanout {
    using H = typename HC::template holder_at<Idx>;
    using lambda_t = std::decay_t<decltype(H::lambda)>;
    static constexpr uint64_t value = functor_static_total<lambda_t>::value;
};

/// Compile-time product of per-level STATIC_DIMS totals across a
/// fusable chain. Equals N (total leaf count) for the fused dispatch's
/// `AggTreeNode<E, D>` allocation. 0 sentinel when not fusable.
template<typename HC, size_t DetAggIdx>
struct AggregateChainStaticTotal {
    template<size_t I>
    static constexpr uint64_t level_total() {
        using H = typename HC::template holder_at<I>;
        using lambda_t = std::decay_t<decltype(H::lambda)>;
        return functor_static_total<lambda_t>::value;
    }
    template<size_t... Is>
    static constexpr uint64_t product(std::index_sequence<Is...>) {
        return (1ULL * ... * level_total<Is>());
    }
    static constexpr uint64_t value =
        AggregateChainFusable<HC, DetAggIdx>::value
            ? product(std::make_index_sequence<DetAggIdx>{})
            : 0ULL;
};

/// Whether a deterministic_aggregate chain rooted before DetAggIdx needs the
/// stride-2 (body + subtree) slot layout. Returns true if any holder in
/// [0, DetAggIdx) is an op that can cascade a sub-DetAggregateView
/// contribution into a subtree slot:
///   - RECURSE — ctx.subtask creates a sub-view that cascades via chain.
///   - Nested FOR_EACH — detected as more than one FOR_EACH in the prefix
///     (the outermost is the spawn site; extras are nested).
///   - SUBFLOW / DEVICE_SUBFLOW — the subflow continuation runs its own
///     chain that ends at DETERMINISTIC_AGGREGATE, with parent_slot in
///     the outer view's subtree slot.
///   - WHILE_LOOP — the loop body / condition tasks reuse the parent
///     view's subtree slot across iterations.
template<typename HC, size_t DetAggIdx>
struct AggregateNeedsSubtreeSlots {
    template<size_t I>
    static constexpr bool is_recurse_or_subflow_or_while() {
        constexpr auto op = HC::template holder_at<I>::operation;
        return op == operator_type::RECURSE
            || op == operator_type::SUBFLOW
            || op == operator_type::DEVICE_SUBFLOW
            || op == operator_type::WHILE_CONDITION
            || op == operator_type::WHILE_BODY;
    }
    template<size_t I>
    static constexpr int is_for_each() {
        return HC::template holder_at<I>::operation == operator_type::FOR_EACH ? 1 : 0;
    }
    template<size_t... Is>
    static constexpr bool any_subtree_spawn(std::index_sequence<Is...>) {
        return (is_recurse_or_subflow_or_while<Is>() || ...);
    }
    template<size_t... Is>
    static constexpr int for_each_count(std::index_sequence<Is...>) {
        return (is_for_each<Is>() + ... + 0);
    }
    static constexpr bool value =
        (DetAggIdx > 0)
        && (any_subtree_spawn(std::make_index_sequence<DetAggIdx>{})
            || for_each_count(std::make_index_sequence<DetAggIdx>{}) > 1);
};

/// Whether the Phase 3 cascade needs the stride-2 (body + subtree) slot
/// layout, OR can use stride-1 (one slot per child). Tighter than
/// `AggregateNeedsSubtreeSlots`: nested-FOR_EACH-only chains have the
/// body slot at intermediate levels unused and the subtree slot at the
/// leaf level unused — half the slots wasted — so they can use stride-1.
/// Only RECURSE / SUBFLOW / DEVICE_SUBFLOW / WHILE_LOOP genuinely need
/// stride-2 because their bodies may both return a value (→ body slot)
/// AND call ctx.subtask (→ subtree slot via chain) on the same logical_tid.
///
/// Memory impact at Billion scale (1024³ pure nested for_each): stride-2
/// per inner AggNode = 64 B header + 2048 × 16 B slots + 136 B FlowTask
/// = 32976 B; stride-1 = 64 B header + 1024 × 16 B slots + 136 B FlowTask
/// = 16584 B. At 1M inner nodes that is 33 GB → 17 GB — halves the
/// pressure on gallatin's tree[0] free list that caused the Billion
/// flake (see [[billion-tree0-saturation]] memory).
template<typename HC, size_t DetAggIdx>
struct AggregateNeedsStride2 {
    template<size_t I>
    static constexpr bool is_subtree_writing_op() {
        constexpr auto op = HC::template holder_at<I>::operation;
        return op == operator_type::RECURSE
            || op == operator_type::SUBFLOW
            || op == operator_type::DEVICE_SUBFLOW
            || op == operator_type::WHILE_CONDITION
            || op == operator_type::WHILE_BODY;
    }
    template<size_t... Is>
    static constexpr bool any(std::index_sequence<Is...>) {
        return (is_subtree_writing_op<Is>() || ...);
    }
    static constexpr bool value =
        (DetAggIdx > 0)
        && any(std::make_index_sequence<DetAggIdx>{});
};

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

// True iff an ArgPack carries a DeviceFuture pointer (its consumer must free it).
// Per-size storage for a for_each child that is launched inline (typed kernel): the
// object lives only for the launch_custom_kernel call (the kernel copies its args by
// value), so it is built in place here instead of on the heap. Busy flag per size;
// a second concurrent inline spawn of the same size falls back to the heap.
template<size_t Bytes> struct alignas(64) InlineTaskStorage { unsigned char bytes[Bytes]; };
// ANDES_STAGE_CHAIN: a typed close stage whose continuation group is statically
// simple (CLOSE_PASSTHROUGH / BUILD_METADATA / TRANSFORM / FILTER / FOR_EACH, block
// size 1, no SUBFLOW in the path) runs that continuation in a one-thread kernel
// TAIL-launched right after the typed kernel --
// a tail launch starts only once the launching grid and everything it launched
// (the typed kernel) are done, and stays at the launcher's nesting depth. The
// continuation's own FOR_EACH launches the next typed stage, which chains again: no
// queue submit, no executor round, no process kernel per stage. The continuation
// task itself is the normal createNextTask object (built through the flow's
// segment table, so no stage type is ever named inside another stage); the
// continuation kernel frees it.
template<typename Exec>
__global__ void typed_chain_continue_kernel(GpuTaskBase* task, Exec* executor, uint32_t round, unsigned int* slot_busy) {
    ANDES_FPROF_SPAN(C_PROC);
    extern __shared__ uint32_t smem[];
    auto allocator = executor->init_allocator(&smem[0], executor->smem_bytes);   // one-thread block
    // Return the inline-launch budget this link held (see GpuTaskBase::
    // inline_slots_held): the typed stage and the launcher that held it are done.
    if (task->inline_slots_held != 0) {
        unsigned int* inl = &executor->inline_launch_used[round % 3];
        if (*reinterpret_cast<volatile unsigned int*>(inl) < Exec::INLINE_LAUNCH_CLOSED)
            atomicSub(inl, (unsigned int)task->inline_slots_held);
        task->inline_slots_held = 0;
    }
    task->run(allocator, round, 0, 0);   // virtual: no concrete stage type named here
    __threadfence();
    if (slot_busy != nullptr && task->is_embedded) atomicExch(slot_busy, 0u);   // chain slot: hand it back
    else if (!task->is_embedded) andes::global_free(task);                     // heap task: it never entered a queue
    else if (slot_busy != nullptr) atomicExch(slot_busy, 0u);
    atomicSub(&executor->chain_pending, 1u);
}

// Is the first argument of a close's stored args (a CudaTuple or an ArgPack) monadic?
template<typename T> struct close_args_first_is_monadic : cuda_tuple_first_is_monadic<T> {};
template<typename... Ts> struct close_args_first_is_monadic<ArgPack<Ts...>> : cuda_tuple_first_is_monadic<CudaTuple<Ts...>> {};

template<size_t Bytes> __device__ InlineTaskStorage<Bytes> andes_inline_task_buf;
template<size_t Bytes> __device__ unsigned int andes_inline_task_busy = 0u;
template<typename TP, size_t I, typename IAT, typename Dims, typename AP> struct InlineChildType;
template<typename TP, size_t I, typename IAT, uint32_t N, typename... Xs>
struct InlineChildType<TP, I, IAT, DIMS<N>, ArgPack<Xs...>> { using type = typename TP::template InPlaceTaskType<I, IAT, N, Xs...>::type; };

template<typename T> struct argpack_has_device_future : std::false_type {};
template<typename... Ts> struct argpack_has_device_future<ArgPack<Ts...>>
    : std::bool_constant<(is_device_future_ptr<std::decay_t<Ts>>::value || ...)> {};

// Allocate + zero-init + register a flow-managed DeviceFuture of a concrete
// type. Centralizes the malloc/memset/register sequence that the SUBFLOW and
// WHILE_BODY handlers (and any future result producer) would otherwise
// hand-roll identically — the duplication that lets initialization drift.
// Zero-inits rather than constructs because the embedded CudaTuple result may
// have no default constructor. Returns nullptr iff the allocator is exhausted;
// callers assert.
template<typename FutureValueType>
__device__ FutureValueType* allocate_flow_future() {
    void* mem = andes::global_malloc(sizeof(FutureValueType));
    if (mem == nullptr) return nullptr;
    auto* f = reinterpret_cast<FutureValueType*>(mem);
    memset(f, 0, sizeof(FutureValueType));
    f->ready = false;
    f->flow_managed = true;
    f->fw_slot = andes::register_framework_alloc(mem);
    return f;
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

/// True iff op is one of the ops the typed kernels (typed_reduce_kernel /
/// typed_run_kernel) know how to execute as a middle-of-chain holder. The
/// typed kernels rely on run_holder_chain_filtered<> which applies
/// TRANSFORMs and honors FILTERs via the per-thread `alive` flag. Other ops
/// (AGGREGATE, CARRY/READD, BUILD_METADATA, FOR_EACH, RECURSE, SUBFLOW, …)
/// need the heavier TaskPathContext machinery and must take the slow path.
__host__ __device__ constexpr bool is_typed_kernel_middle_op(operator_type op) {
    return op == operator_type::TRANSFORM || op == operator_type::FILTER;
}

/// Detect whether a HolderChain is eligible for the typed_reduce_kernel fast
/// path. The kernel walks holders [0, N-1) via run_holder_chain_filtered<>(),
/// applying TRANSFORMs and honoring FILTERs, then commits the last result
/// into the reducer (gated by the per-thread `alive` flag). The chain is
/// eligible if:
///   - the last holder is REDUCE with a reducer that supports the fast path
///     (identity/combine/commit reducer interface), AND
///   - every holder before the REDUCE is a TRANSFORM or FILTER.
///
/// Eligible shapes include [REDUCE], [T, REDUCE], [T, T, REDUCE],
/// [T, F, T, REDUCE], … — any mix of TRANSFORMs and FILTERs, then REDUCE.
// ── Lever B: recurse->reduce continuation detection ────────────────────────
// Given a recurse task's TaskPath and its ContinuationIndex (the fused group
// that runs immediately after the recurse body), determine whether that
// continuation is a REDUCE and, if so, expose the reducer R (static combine/
// identity via ReducerWrapper) and element type E. The framework uses these to
// fold a recurse subtree inline once the frontier saturates — combining node contributions
// with R::combine and contributing to the reducer once per folded subtree. Any
// non-REDUCE (or out-of-range) continuation yields has_reduce=false (no fold;
// still correct via the normal spawn path).

// The continuation group's first holder (reduce is a non-fusable group of one).
template<typename TaskPath, size_t CI>
struct ContinuationHolder0 {
    using FG = std::decay_t<decltype(std::declval<typename TaskPath::fused_groups_type>().template get<CI>())>;
    using HC = decltype(HolderChain(std::declval<FG>()));
    using type = typename HC::template holder_at<0>;
};

// SFINAE: does reducer R have the runtime reducer interface the executor uses —
// an instance get_result() plus a single-value operator()(ctx, E)? (Folding
// also needs a static combine; see holder_fold_api.) SFINAE-safe:
// a holder's lambda_type that is not a single-value reducer (plain functors,
// multi-arg reducers) yields false with no hard error, so that flow simply does
// not coarsen and takes the ordinary spawn path. E = the reducer's value type,
// deduced from get_result(); defaults to a harmless int.
template<typename R, typename = void>
struct reducer_fold_api : std::false_type { using E = int; };
template<typename R>
struct reducer_fold_api<R, std::void_t<
        decltype(std::declval<R>().get_result()),
        decltype(std::declval<R&>()(std::declval<andes::FoldCtx&>(),
                 std::declval<std::decay_t<decltype(std::declval<R>().get_result())>>()))>>
    : std::true_type {
    using E = std::decay_t<decltype(std::declval<R>().get_result())>;
};

// Foldability of a continuation holder H: true iff H is a REDUCE whose reducer
// drives the fold. SFINAE-safe for ANY holder shape — a holder with no
// lambda_type (e.g. for_each), a non-REDUCE op, or a reducer that isn't a
// single-value accumulator all resolve to false without instantiating
// reducer_value_type_of (which itself hard-errors on legacy reducers).
template<typename H, typename = void>
struct holder_fold_api : std::false_type { using R = void; using E = int; };
// Folding additionally requires a static R::combine (the LambdaReducer family:
// sum_reducer, ...). A legacy accumulator struct would be folded by driving a
// LOCAL instance through its operator(), and those operators are atomics on the
// instance's own state -- an atomic on a thread's local memory is undefined, and
// on sm_120 it returned wrong totals (legacy reducer + .saturate<1024>() over a
// binary tree: 1024 instead of 2^depth leaves). Such reducers take the ordinary,
// always-correct spawn path instead.
template<typename H>
struct holder_fold_api<H, std::void_t<typename H::lambda_type>>
    : std::bool_constant<H::operation == operator_type::REDUCE &&
                         reducer_fold_api<typename H::lambda_type>::value &&
                         reducer_has_static_combine<typename H::lambda_type,
                                                    typename reducer_fold_api<typename H::lambda_type>::E>::value> {
    using R = typename H::lambda_type;
    using E = typename reducer_fold_api<R>::E;
};

// Primary (out-of-range CI, or the general fallback) => not foldable. The
// in-range specialization probes the continuation holder; ContinuationHolder0
// (and thus get<CI>) is only instantiated when CI is in range.
template<typename TaskPath, size_t CI, bool InRange = (CI < TaskPath::fused_groups_type::size())>
struct RecurseReduceInfo {
    static constexpr bool has_reduce = false;
    using E = int;      // dummy; unused when has_reduce is false
    using R = void;
};

template<typename TaskPath, size_t CI>
struct RecurseReduceInfo<TaskPath, CI, true> {
    using H = typename ContinuationHolder0<TaskPath, CI>::type;
    static constexpr bool has_reduce = holder_fold_api<H>::value;
    using R = std::conditional_t<has_reduce, typename holder_fold_api<H>::R, void>;
    using E = typename holder_fold_api<H>::E;
};

// ── Close fold: recurse -> close continuation detection ────────────────────
// The recurse at fused group CI-1 close-folds (serial_fold.cuh, SerialCloseCtx)
// when
//   - its continuation group CI is a lone CLOSE (CLOSE is non-fusable, so a
//     group whose first holder is CLOSE is exactly [CLOSE]; a transform/filter
//     between the recurse and the close lands in that group and disables the
//     fold, since those would then have to run per node),
//   - the flow has no deterministic_reduce / deterministic_aggregate (their
//     per-subtask view slots are allocated by every ctx.subtask), and
//   - the recurse holder was given a .saturate (compile-time Saturate != 0), so
//     recurse -> close flows without one compile exactly as before.
template<typename H, typename = void>
struct holder_saturate_width : std::integral_constant<uint32_t, 0u> {};
template<typename H>
struct holder_saturate_width<H, std::void_t<decltype(H::saturate)>>
    : std::integral_constant<uint32_t, (uint32_t)H::saturate> {};

template<typename TaskPath, size_t CI,
         bool InRange = (CI >= 1 && CI < TaskPath::fused_groups_type::size())>
struct RecurseCloseInfo {
    static constexpr bool has_close = false;
};

template<typename TaskPath, size_t CI>
struct RecurseCloseInfo<TaskPath, CI, true> {
    using H = typename ContinuationHolder0<TaskPath, CI>::type;
    using RG = std::decay_t<decltype(std::declval<typename TaskPath::fused_groups_type>().template get<CI - 1>())>;
    using RHC = decltype(HolderChain(std::declval<RG>()));
    using RH = typename RHC::template holder_at<RHC::num_holders - 1>;
    using LC = typename ConvertTupleToHolderChain<typename TaskPath::injected_chain_type>::type;
    static constexpr bool no_det =
        FindDeterministicReduceIndex<LC, 0, LC::num_holders>::value >= LC::num_holders &&
        FindDeterministicAggregateIndex<LC, 0, LC::num_holders>::value >= LC::num_holders;
    static constexpr bool has_close =
        H::operation == operator_type::CLOSE &&
        RH::operation == operator_type::RECURSE &&
        holder_saturate_width<RH>::value != 0u &&
        no_det;
};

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

        // True iff every holder in [0, Num-1) is TRANSFORM or FILTER.
        // For Num==1 the index pack is empty, so the standalone-reduce
        // chain trivially passes this check.
        template<typename Seq>
        struct all_middle_typed_ops;

        template<size_t... Is>
        struct all_middle_typed_ops<std::index_sequence<Is...>>
            : std::bool_constant<((is_typed_kernel_middle_op(
                HolderChainType::template holder_at<Is>::operation)) && ...)> {};

        using middle_indices = std::make_index_sequence<(Num > 0) ? (Num - 1) : 0>;

        static constexpr bool value =
            (last_holder::operation == operator_type::REDUCE) &&
            has_supports_fast<last_holder>::value &&
            all_middle_typed_ops<middle_indices>::value;
    };

    static constexpr bool value = check<N>::value;
};


// ── Close arrivals: can more than one task enter a close's group? ────────────
// A close's CloseMetadata is built by the BUILD_METADATA at the start of its
// segment; every task that carries it into the close's group is an arrival.
// Between that builder and the close, TRANSFORM / FILTER / monadic adapters /
// CARRY / READD keep the task count, one FOR_EACH turns one task into one child
// task (with many logical tasks), and a WAVE hands one continuation per launch.
// Anything else (a second FOR_EACH, RECURSE, FRONTIER, WHILE, SUBFLOW, ...)
// can bring several tasks into the close's group under the SAME metadata. The
// typed CLOSE kernel path picks its winner inside one task (logical task 0 /
// the first alive element) and forwards that task's continuation
// unconditionally, so it is exact only for single-arrival closes; a
// multi-arrival close must take the generic path, whose per-thread
// CloseMetadata::try_finalize() + deferred continuation is the documented
// single-winner join.
template<typename H, typename = void>
struct holder_builds_close_meta : std::false_type {};
template<typename H>
struct holder_builds_close_meta<H, std::void_t<decltype(H::meta_type)>>
    : std::bool_constant<H::operation == operator_type::BUILD_METADATA && H::meta_type == metadata_type::CLOSE> {};

__host__ __device__ constexpr bool close_arrival_keeps_tasks(operator_type op) {
    return op == operator_type::TRANSFORM || op == operator_type::FILTER ||
           op == operator_type::BUILD_METADATA || op == operator_type::CARRY ||
           op == operator_type::READD || op == operator_type::UNWRAP_PRESENT ||
           op == operator_type::UNWRAP_OR || op == operator_type::WRAP_IN ||
           op == operator_type::WAVE;
}

template<typename TaskPath, size_t GroupIndex>
struct CloseGroupMultiArrival {
    using TP = std::remove_reference_t<TaskPath>;
    using LC = typename ConvertTupleToHolderChain<typename TP::injected_chain_type>::type;
    template<size_t G>
    static constexpr size_t group_size() {
        using FG = std::decay_t<decltype(std::declval<typename TP::fused_groups_type>().template get<G>())>;
        return decltype(HolderChain(std::declval<FG>()))::num_holders;
    }
    static constexpr size_t first_holder = []<size_t... Gs>(std::index_sequence<Gs...>) constexpr {
        return (size_t{0} + ... + group_size<Gs>());
    }(std::make_index_sequence<GroupIndex>{});
    static constexpr size_t close_index = first_holder + group_size<GroupIndex>() - 1;   // the group's last holder
    // Ops of the injected chain, and which are close-metadata builders.
    static constexpr auto ops = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        struct A { operator_type op[sizeof...(Is) + 1]; bool builder[sizeof...(Is) + 1]; } a{};
        ((a.op[Is] = LC::template holder_at<Is>::operation,
          a.builder[Is] = holder_builds_close_meta<typename LC::template holder_at<Is>>::value), ...);
        return a;
    }(std::make_index_sequence<LC::num_holders>{});
    static constexpr bool compute() {
        size_t b = close_index;
        while (b > 0) { --b; if (ops.builder[b]) break; }
        if (!ops.builder[b]) return false;           // no close metadata: nothing to share
        uint32_t for_each = 0;
        for (size_t i = b + 1; i < close_index; ++i) {
            if (ops.op[i] == operator_type::FOR_EACH) { if (++for_each > 1) return true; }
            else if (!close_arrival_keeps_tasks(ops.op[i])) return true;
        }
        return false;
    }
    static constexpr bool value = compute();
};
// Only groups of a real TaskPath are checked (tracing / stub tasks: false).
template<typename TP, size_t G, typename = void>
struct CloseMultiArrivalOf : std::false_type {};
template<typename TP, size_t G>
struct CloseMultiArrivalOf<TP, G, std::void_t<typename std::remove_reference_t<TP>::injected_chain_type,
                                              typename std::remove_reference_t<TP>::fused_groups_type>>
    : std::bool_constant<CloseGroupMultiArrival<TP, G>::value> {};

// Whether a group's holder chain takes the CLOSE-ending typed fast path: last
// holder is CLOSE and every earlier holder is a typed middle op (TRANSFORM /
// FILTER). Mirrors FlowTask::has_close_ending, factored out so the ANDES_STATS
// report can classify each fused group's kernel host-side (and kept in sync).
template<typename HolderChainType>
struct HolderChainHasCloseEnding {
    static constexpr bool compute() {
        if constexpr (HolderChainType::num_holders > 0) {
            if constexpr (HolderChainType::template holder_at<HolderChainType::num_holders - 1>::operation
                          != operator_type::CLOSE) {
                return false;
            } else {
                return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((is_typed_kernel_middle_op(
                        HolderChainType::template holder_at<Is>::operation)) && ...);
                }(std::make_index_sequence<HolderChainType::num_holders - 1>{});
            }
        }
        return false;
    }
    static constexpr bool value = compute();
};

// Which kernel a fused group's holder chain dispatches. Used by the ANDES_STATS
// per-group report to name the kernel + attach its occupancy.
enum class ChainKernelKind { TypedReduce = 0, TypedClose = 1, Generic = 2 };

template<typename HolderChainType>
constexpr ChainKernelKind chain_kernel_kind() {
    if constexpr (LastHolderIsFastReduce<HolderChainType>::value)  return ChainKernelKind::TypedReduce;
    else if constexpr (HolderChainHasCloseEnding<HolderChainType>::value) return ChainKernelKind::TypedClose;
    else return ChainKernelKind::Generic;
}


// Lightweight whole-block team, returned only on explicit request via
// get_full_block_team<BS>(). sync()/shfl()/thread_rank() lower to
// __syncthreads() + threadIdx + a shared-memory broadcast rather than the
// cooperative_groups::tiled_partition<BS> path. For BS>32 the cg tile's
// .sync() emits a heavier multi-warp tile barrier and its .shfl() routes
// through shared memory implicitly; on sync/atomic-heavy block<BS> kernels
// (e.g. a segmented sieve) that measured ~2x slower on H200 (sieve at N=1e10:
// 114ms -> 59ms). It models ONLY the full block, so it is correct only when
// blockDim.x == BS (one logical task per CUDA block, which the typed-kernel
// launch guarantees for BS>1) and cannot be sub-partitioned into warp tiles —
// hence it is opt-in via a distinct accessor, not the default team.
template<uint32_t BS>
struct LightBlockTeam {
    __device__ uint32_t thread_rank() const { return threadIdx.x % BS; }
    __device__ uint32_t size() const { return BS; }
    __device__ void sync() const { __syncthreads(); }
    template<typename T>
    __device__ T shfl(T val, uint32_t src) const {
        __shared__ T _shfl_tmp;
        if (threadIdx.x % BS == src) _shfl_tmp = val;
        __syncthreads();
        T result = _shfl_tmp;
        __syncthreads();
        return result;
    }
};

// Lightweight N-wide (N <= 32) sub-warp team: the sub-warp sibling of LightBlockTeam.
// Tiles the CUDA block into contiguous, warp-aligned N-lane sub-groups (sub-group
// g = threadIdx.x / N, lane = threadIdx.x % N), so one block<K> task can cooperatively
// run K/N independent tiles at once. sync()/shfl()/shfl_up() lower to native
// __syncwarp/__shfl_*_sync on the N-lane segment instead of a cooperative_groups
// tiled_partition<N> — the cg tile path carries a Blackwell (sm_120) penalty on
// sync/shfl-heavy tiled kernels (measured ~2x on the tile-SpGEMM symbolic pass; neutral
// on sm_90). Unlike a cg tile it cannot be sub-partitioned; use get_tile_team<N>() for that.
template<uint32_t N>
struct LightTileTeam {
    static_assert(N > 0 && N <= 32 && (N & (N - 1)) == 0,
                  "LightTileTeam<N>: N must be a power of 2 in [1, 32].");
    __device__ __forceinline__ unsigned mask() const {
        unsigned seg = (N == 32u) ? 0xFFFFFFFFu : ((1u << N) - 1u);
        return seg << (((threadIdx.x & 31u) / N) * N);   // this sub-group's N lanes in its warp
    }
    __device__ uint32_t thread_rank() const { return threadIdx.x % N; }      // lane within the tile
    __device__ uint32_t meta_group_rank() const { return threadIdx.x / N; }  // which tile in the block
    __device__ uint32_t size() const { return N; }
    __device__ void sync() const { __syncwarp(mask()); }
    template<typename T> __device__ T shfl(T val, uint32_t src) const {
        return __shfl_sync(mask(), val, src, N);
    }
    template<typename T> __device__ T shfl_up(T val, uint32_t delta) const {
        return __shfl_up_sync(mask(), val, delta, N);
    }
};

namespace detail {
// The producing for_each's fan-out sizes, carried by KernelArgs and LightCtx
// so typed kernels can answer get_coords() for DIMS<N>, N > 1. Empty for 1-D
// fan-outs (empty-base optimization: zero bytes), so 1-D kernels are unchanged.
// A plain array, not DIMS<N>: DIMS has a user-provided copy constructor and
// device-side (CDP) launches only accept trivially copyable arguments.
template <uint32_t N>
struct FanoutSizes { uint64_t coord_sizes[N]; };
template <>
struct FanoutSizes<1> {};
} // namespace detail

// Lightweight context for typed kernels — minimal register footprint.
// Templated on the executor type so we can expose defer_free without a vtable
// indirection: typed kernels already carry the executor pointer as a kernel
// argument, so storing one extra pointer in LightCtx is the cheapest possible
// way to forward defer_free to the per-executor queue.
template<uint32_t BS, typename ExecutorType = void, uint32_t NDIMS = 1>
struct LightCtx : detail::FanoutSizes<NDIMS> {
    // Held BY VALUE, not by reference: smem_allocator is an 8-byte POD (base_off
    // + capacity) whose only mutable state — the bump offset — lives in shared
    // memory (shared_base()[0]), NOT in the struct. base_off/capacity are
    // per-thread constants, so a by-value copy is semantically identical to a
    // reference while letting ptxas drop it entirely for functors that never
    // call ctx.allocate() (a reference member is an aliasing barrier that pins
    // the allocator live across the whole functor body — ~2 wasted registers
    // on the register-sensitive block-cooperative close path).
    smem_allocator alloc;
    ExecutorType* executor;
    uint64_t tid;
    uint32_t block_rank_val;
    bool filter_passed = true;
    static constexpr uint32_t block_size = BS;

    // Not an aggregate any more (it has a base), so keep the brace-init shape
    // every typed kernel uses: LCtx ctx{allocator, executor, tid, block_rank}.
    __device__ LightCtx(smem_allocator a, ExecutorType* e, uint64_t t, uint32_t rank)
        : alloc(a), executor(e), tid(t), block_rank_val(rank) {}

    __device__ uint64_t get_task_id() const { return tid; }
    __device__ uint64_t get_tid() const { return tid; }
    __device__ uint32_t get_block_rank() const { return block_rank_val; }

    // Coordinates of this task in the producing for_each's fan-out, matching
    // TaskPathContext::get_coords() on the generic path: the flat task id for a
    // 1-D fan-out, and coord_dims.get_dims_from_tid(tid) for DIMS<N>, N > 1.
    __device__ auto get_coords() const {
        if constexpr (NDIMS == 1) return DIMS<1>{tid};
        else return max_dims().get_dims_from_tid(tid);
    }
    __device__ auto get_max_coords() const {
        if constexpr (NDIMS == 1) return DIMS<1>{0};
        else return max_dims();
    }
private:
    __device__ DIMS<NDIMS> max_dims() const {
        return [&]<size_t... I>(std::index_sequence<I...>) { return DIMS<NDIMS>(this->coord_sizes[I]...); }(
            std::make_index_sequence<NDIMS>{});
    }
public:

    // Default block-wide cooperative team: a cooperative_groups tile spanning
    // the whole block. General-purpose — sub-partitionable into warp tiles and
    // supporting the full cg collective API (sync/shfl/reduce/scan).
    __device__ auto get_block_team() const {
        return cooperative_groups::tiled_partition<BS>(cooperative_groups::this_thread_block());
    }

    // Opt-in lightweight whole-block team for sync/atomic-heavy block<BS>
    // kernels. sync()/shfl()/thread_rank() lower to __syncthreads() + threadIdx
    // instead of the cooperative_groups tile path (see LightBlockTeam above for
    // why that is faster for BS>32). Spans the WHOLE block, so it is only
    // correct when blockDim.x == BS (guaranteed by the typed-kernel launch for
    // BS>1). ExpectBS pins the block width the caller assumes: a mismatch with
    // the flow's active .block<N>() is a hard compile error rather than a silent
    // wrong-width __syncthreads.
    template<uint32_t ExpectBS>
    __device__ LightBlockTeam<BS> get_full_block_team() const {
        static_assert(ExpectBS == BS,
            "get_full_block_team<N>(): N must equal the flow's active block_size "
            "(the .block<N>() applied to this op). This team syncs the whole CUDA "
            "block via __syncthreads(), so its width is fixed to the group's true "
            "block_size; a differing N would sync the wrong set of threads.");
        return LightBlockTeam<BS>{};
    }
    // Sub-block tile of N threads partitioned off the block team. Users who
    // want cooperative tiles within a block call this with the tile width
    // they need — N must be a power-of-2 divisor of BS.
    template<uint32_t N>
    __device__ auto get_tile_team() const {
        return cooperative_groups::tiled_partition<N>(get_block_team());
    }
    // Opt-in lightweight N-wide (N<=32) sub-warp team: the sub-warp sibling of
    // get_full_block_team. Returns a LightTileTeam<N> whose sync()/shfl()/shfl_up()
    // lower to native __syncwarp/__shfl_*_sync instead of cooperative_groups, avoiding
    // the cg-tile Blackwell penalty on sync/shfl-heavy tiled kernels (e.g. a block<256>
    // op running 256/N cooperative N-lane tiles). N must be a power-of-2 <= 32.
    template<uint32_t N>
    __device__ LightTileTeam<N> get_light_tile_team() const {
        static_assert(N <= 32, "get_light_tile_team<N>(): N must be <= 32 (sub-warp width).");
        return LightTileTeam<N>{};
    }
    __device__ void* allocate(uint32_t n_bytes) { return alloc.allocate(n_bytes); }
    // Team-collective allocation (offset broadcast keeps the pointer shared-provable;
    // see smem_allocator::allocate(n, team)).
    template<typename Group>
    __device__ __forceinline__ void* allocate(uint32_t n_bytes, Group& team) {
        return alloc.allocate(n_bytes, team);
    }
    // Block-cooperative scratch as a pointer with a COMPILE-TIME offset off the
    // extern __shared__ decl, so accesses through it lower to LDS/STS (shared) —
    // unlike ctx.allocate(), whose runtime bump offset makes nvcc treat the
    // handed-out pointer as generic (LD/ST: slower + extra address math; measured
    // 69 generic ops / 600 instrs vs the raw kernel's 31 shared / 272). No atomic,
    // no team/shfl, no __syncthreads: every thread derives the same pointer. One
    // region for the whole block; valid on the executor base allocator (base_off
    // == 0, which the for_each/typed paths use). n_bytes is only capacity-checked.
    __device__ void* smem_scratch(uint32_t n_bytes) {
        uint32_t adj = alloc.round_bytes_up(n_bytes);
        if (alloc.capacity == 0u || adj > alloc.capacity) smem_allocate_failed(n_bytes, adj, alloc.capacity);
        extern __shared__ uint32_t __andes_dyn_smem[];
        return reinterpret_cast<char*>(__andes_dyn_smem) + 16;
    }

    // Block-cooperative BUMP allocation that stays in shared memory (LDS/STS) for
    // MULTIPLE requests — unlike allocate(), whose base_off/%capacity/atomic
    // machinery obscures the __shared__ origin so handed-out pointers go generic.
    // The trick is to re-derive `extern __shared__ __andes_dyn_smem[]` INLINE here
    // and return base + cursor; nvcc traces the shared origin and the runtime
    // cursor rides along in the shared window (verified in SASS: 3 requests, all
    // LDS/STS). The cursor + a broadcast slot live in the 16B header (words [0],
    // [1]). Contract: ALL block threads must call it together (thread-0 bump +
    // __syncthreads broadcast); do NOT mix with allocate() (they share the header
    // cursor). Valid on the base allocator (base_off == 0). Prefer smem_scratch()
    // when a single region for the whole block suffices (fewer syncs).
    template<uint32_t B = BS>
    __device__ void* smem_alloc_block(uint32_t n_bytes) {
        static_assert(B > 1, "ctx.smem_alloc_block() is block-cooperative (every thread of a .block<N>() task calls it together); a block-size-1 task has no block to cooperate with. Use ctx.allocate() (per-task) instead, or give the stage a .block<N>() with N > 1.");
        extern __shared__ uint32_t __andes_dyn_smem[];
        uint32_t adj = alloc.round_bytes_up(n_bytes);
        if (threadIdx.x == 0) {
            uint32_t cur = __andes_dyn_smem[0];   // cursor (starts at 16)
            __andes_dyn_smem[1] = cur;            // broadcast the grant
            __andes_dyn_smem[0] = cur + adj;      // bump
        }
        __syncthreads();
        uint32_t granted = __andes_dyn_smem[1];
        if (alloc.capacity == 0u || granted + adj > alloc.capacity + 16u)
            smem_allocate_failed(n_bytes, adj, alloc.capacity);
        __syncthreads();  // let all threads read the grant before the next call bumps
        return reinterpret_cast<char*>(__andes_dyn_smem) + granted;
    }
    __device__ void kill_task() { filter_passed = false; }

    // rounds_remaining: 0 (default) = free at end of current round;
    // 1 = end of next round; ... up to 15. See Executor::defer_free.
    template<typename T>
    __device__ void defer_free(T* allocation, uint32_t rounds_remaining = 0) {
        executor->defer_free((void*)allocation, rounds_remaining);
    }

    // Task-scoped global-memory scratch — see TaskPathContext::allocate_scratch
    // for the contract. Lives here too so functors that may run under either
    // context (TaskPathContext for heavy tasks, LightCtx for typed kernels)
    // can use the same call site.
    template<typename T>
    __device__ T* allocate_scratch(uint64_t n) {
        T* p = static_cast<T*>(andes::global_malloc(n * sizeof(T)));
        if (p != nullptr) {
            executor->defer_free(static_cast<void*>(p));
        }
        return p;
    }

    // Block-wide (task-team-wide) tree reduction — see TaskPathContext for
    // the contract. Reducer needs identity()/combine() statics.
    template<typename Reducer, typename T>
    __device__ T reduce_block(T value) {
        return ::andes::reduce_block<Reducer>(*this, value);
    }

    /// Block-wide inclusive prefix scan.
    template<typename Reducer, typename T>
    __device__ T scan_block(T value) {
        return ::andes::scan_block<Reducer>(*this, value);
    }

    /// Block-wide exclusive prefix scan.
    template<typename Reducer, typename T>
    __device__ T exclusive_scan_block(T value) {
        return ::andes::exclusive_scan_block<Reducer>(*this, value);
    }
};

// POD struct for typed kernels — no vtable, decoupled from FlowTask
template<typename HolderChainType, typename TaskPathType, uint32_t BS, size_t TIdx, typename InitialArgsTuple, uint32_t NDims, typename... Args>
struct KernelArgs : detail::FanoutSizes<NDims> {   // coord_sizes: the producing for_each's fan-out (N > 1 only)
    ArgPack<Args...> args;
    HolderChainType holder_chain;
    TaskPathType* task_path_ptr;
    ReducerMetadataBase* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    ReducerMetadataBase* parent_reducer_ptr;
    static constexpr uint32_t block_size = BS;
    static constexpr uint32_t n_dims = NDims;
    static constexpr size_t task_index = TIdx;
    using initial_args_tuple = InitialArgsTuple;
    using holder_chain_type_alias = HolderChainType;
    using task_path_type = TaskPathType;
};

/// Copy the producing for_each's fan-out sizes (DIMS<N>, N > 1) into a kernel's
/// LightCtx so ctx.get_coords() returns N-d coordinates. No-op for 1-D fan-outs.
template<typename KArgs, typename C>
__device__ __forceinline__ void set_fanout_sizes(C& ctx, const KArgs& kargs) {
    if constexpr (KArgs::n_dims > 1) { for (uint32_t d = 0; d < KArgs::n_dims; ++d) ctx.coord_sizes[d] = kargs.coord_sizes[d]; }
}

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

/// Filter-aware variant of run_holder_chain. Walks holders [I..Stop) and
/// honors FILTER holders by tracking a per-thread `alive` flag. Once `alive`
/// flips false, subsequent TRANSFORMs are skipped — their result slots are
/// default-constructed so the deduced return type stays consistent across
/// the compile-time chain. Callers gate the final commit/forward on
/// `alive` to mirror the slow-path execute_chain semantics where a
/// filter-rejected task contributes nothing downstream.
///
/// Filter return-style: both `return bool` and `ctx.kill_task()` styles are
/// honored — we set ctx.filter_passed=true before each filter and check
/// it after; rejecting predicates either return false or flip the ctx flag.
template<size_t I, size_t Stop, typename HolderChainType, typename Ctx, typename ArgPackType>
__device__ auto run_holder_chain_filtered(HolderChainType& holders, Ctx& ctx, ArgPackType args, bool& alive) {
    if constexpr (I >= Stop) {
        return args;
    } else {
        auto& holder = holders.holders.template get<I>();
        using holder_t = std::decay_t<decltype(holder)>;
        constexpr auto op = holder_t::operation;
        if constexpr (op == operator_type::FILTER) {
            // Filter doesn't change args — pass through unchanged. Only apply
            // the predicate while alive; once we're dead we stop calling user
            // code entirely.
            if (alive) {
                ctx.filter_passed = true;
                // Apply via the holder operator() so monad-aware filter dispatch
                // (lambda_holder::apply for FILTER) sees the same code path as
                // the slow execute_chain. Return is bool-castable.
                bool passed = static_cast<bool>(args.apply_with_context(holder, ctx));
                if (!passed || !ctx.filter_passed) alive = false;
            }
            return run_holder_chain_filtered<I + 1, Stop>(holders, ctx, args, alive);
        } else {
            // TRANSFORM. Compute the result type from a hypothetical apply so
            // both the alive and dead branches return the same type. The dead
            // branch returns a default-constructed value of that type — no
            // user lambda is invoked, no memory is touched on the dead path.
            using result_t = std::decay_t<decltype(args.apply_with_context(holder.lambda, ctx))>;
            result_t result{};
            if (alive) {
                result = args.apply_with_context(holder.lambda, ctx);
            }
            if constexpr (I + 1 >= Stop) {
                return result;
            } else {
                if constexpr (is_cuda_tuple<result_t>::value) {
                    auto next_args = tuple_to_argpack(result);
                    return run_holder_chain_filtered<I + 1, Stop>(holders, ctx, next_args, alive);
                } else {
                    auto next_args = make_arg_pack(result);
                    return run_holder_chain_filtered<I + 1, Stop>(holders, ctx, next_args, alive);
                }
            }
        }
    }
}

// Per-task body of the close-ending typed kernels, shared by the grid-stride
// typed_run_kernel and the no-loop typed_run_close_blockwise. Factoring it here
// keeps the two launch shapes identical while letting the blockwise kernel
// compile with NONE of the grid-stride bookkeeping (base / n_logical_tasks /
// stride) live across the inlined functor — the register reduction that lifts
// occupancy on the block-cooperative close path (see
// andes_database/TYPED_RUN_KERNEL_OPT.md).
template<typename KArgs, typename ExecutorType, typename LCtx, typename ArgPackType>
__device__ __forceinline__ void run_typed_close_task(
    KArgs& kargs, LCtx& ctx, ArgPackType local_args,
    uint64_t logical_tid, uint32_t block_rank, void* close_dest) {
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t N = HCT::num_holders;
    constexpr bool last_is_close = (HCT::template holder_at<N - 1>::operation == operator_type::CLOSE);
    constexpr size_t run_count = last_is_close ? (N - 1) : N;
    // Fast path for for_each -> transform -> close: a single TRANSFORM before
    // CLOSE. No FILTER, so every task survives and logical task 0 is always the
    // valid "first surviving" forward — a single designated block writes it, no
    // cross-grid atomicCAS (that CAS contention measured ~2.9x slower on the
    // segmented sieve). Any FILTER falls to the generic try_finalize path below.
    constexpr bool fast_single_transform =
        last_is_close && (run_count == 1) &&
        (HCT::template holder_at<0>::operation == operator_type::TRANSFORM);

    if constexpr (run_count == 0) {
        // CLOSE-only group: thread 0 of logical task 0 writes input args directly.
        if (logical_tid == 0 && block_rank == 0 && close_dest != nullptr) {
            using dest_type = decltype(local_args);
            *static_cast<dest_type*>(close_dest) = local_args;
        }
    } else if constexpr (fast_single_transform) {
        bool alive = true;
        auto result = run_holder_chain_filtered<0, run_count>(
            kargs.holder_chain, ctx, local_args, alive);
        if (logical_tid == 0 && block_rank == 0 && close_dest != nullptr) {
            using R = std::decay_t<decltype(result)>;
            if constexpr (is_arg_pack_v<R>) {
                *static_cast<R*>(close_dest) = result;
            } else {
                auto result_pack = tuple_to_argpack(result);
                *static_cast<std::decay_t<decltype(result_pack)>*>(close_dest) = result_pack;
            }
        }
    } else {
        // Filter-aware [T, F, ..., CLOSE]: the first ALIVE task across the grid
        // wins the forward via CloseMetadata::try_finalize()'s atomicCAS. Filtered
        // tasks never reach the write, matching the slow path's first-surviving
        // semantics. Only the lowest wanting lane of each warp tries the CAS: a
        // per-element try_finalize on one address cost ~1 ms at 64M tasks.
        bool alive = true;
        auto result = run_holder_chain_filtered<0, run_count>(
            kargs.holder_chain, ctx, local_args, alive);
        if constexpr (last_is_close) {
            const bool want = alive && block_rank == 0 && close_dest != nullptr;
            const unsigned want_mask = __ballot_sync(__activemask(), want);
            if (want && (threadIdx.x & 31u) == (unsigned)(__ffs(want_mask) - 1)) {
                {
                    using args_t   = std::decay_t<decltype(local_args)>;
                    using close_output =
                        typename CloseOutputType<0, run_count, HCT, args_t>::type;
                    auto* meta = static_cast<CloseMetadata<close_output>*>(kargs.reducer_ptr);
                    if (meta != nullptr && meta->try_finalize()) {
                        using R = std::decay_t<decltype(result)>;
                        if constexpr (is_arg_pack_v<R>) {
                            *static_cast<R*>(close_dest) = result;
                        } else {
                            auto result_pack = tuple_to_argpack(result);
                            *static_cast<std::decay_t<decltype(result_pack)>*>(close_dest) = result_pack;
                        }
                    }
                }
            }
        }
    }
}

// This kernel is launched with blockDim = block_sz (= BlockSize==1 ?
// ExecutorBlockSize : BlockSize; see launch_custom_kernel).
//
// __launch_bounds__ is OFF by default. Measured on the SSB star-scan (a
// block<256> cooperative transform + close, sm_120): once the per-task
// scaffolding was slimmed (by-value smem_allocator in LightCtx + the BS>1
// single-task-per-block loop specialization below), ptxas's UNBOUNDED heuristic
// produced 38 regs / 100% occupancy, whereas __launch_bounds__(256) made it
// spend registers up to the bound's budget — 50 regs / 83% occupancy. The bound
// is thus counterproductive on the register-sensitive heavy path (it helps only
// a fat unbounded kernel, which the scaffolding changes eliminated).
//
// Escape hatch: -DANDES_TYPED_LAUNCH_BOUNDS=1 re-enables the matching bound. Use
// it only if a large .block<N>() (N>256) chain fails to launch register-limited
// — the bound caps registers so the wide block fits — since it otherwise costs
// occupancy here.
#ifndef ANDES_TYPED_LAUNCH_BOUNDS
#define ANDES_TYPED_LAUNCH_BOUNDS 0
#endif
template<typename KArgs, typename ExecutorType>
#if ANDES_TYPED_LAUNCH_BOUNDS
__global__ void __launch_bounds__(KArgs::block_size == 1u ? ExecutorType::ExecutorBlockSize : KArgs::block_size)
#else
__global__ void
#endif
typed_run_kernel(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks, void* close_dest) {
    ANDES_KOCC(0);
    ANDES_FPROF_SPAN(C_TYPED);
#ifdef ANDES_CTRL_TRACE
    if (blockIdx.x == 0 && threadIdx.x == 0) ANDES_CTRL_STAMP(20);
    struct _CtEnd { __device__ ~_CtEnd() { if (blockIdx.x == 0 && threadIdx.x == 0) ANDES_CTRL_STAMP(21); } } _ct_end;
#endif
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS, ExecutorType, KArgs::n_dims>;

    extern __shared__ uint32_t smem[];
    // Allocator capacity must match the launch reservation chosen in
    // launch_custom_kernel: a per-flow .smem<N>() override (incl. 0) drives both,
    // so an over-capacity allocate on a smem-free launch traps instead of writing
    // past the zero-size region. Unset => executor's runtime smem_bytes.
    constexpr uint32_t declared_smem = KArgs::task_path_type::declared_smem;
    const uint32_t alloc_cap =
        (declared_smem == flow_smem_unset) ? executor->smem_bytes : declared_smem;
    auto allocator = smem_allocator(&smem[0], alloc_cap);
#ifdef ANDES_STATS
    unsigned long long _andes_t0 = clock64();
#endif
    auto local_args = kargs.args;
    // For BS>1 (a block-cooperative op) the launch pins blockDim.x == BS, so each
    // CUDA block runs exactly ONE logical task per grid-stride step:
    // tasks_per_cuda_block==1, local_task_id==0, block_rank==threadIdx.x, and the
    // task is always valid. Specializing on that (compile-time) drops the div/mod,
    // the second loop index, and the per-iteration validity branch — state that
    // otherwise stays live across the (heavy) functor body and costs occupancy.
    uint32_t tasks_per_cuda_block, local_task_id, block_rank;
    if constexpr (BS > 1) {
        tasks_per_cuda_block = 1u; local_task_id = 0u; block_rank = threadIdx.x;
    } else {
        tasks_per_cuda_block = blockDim.x / BS; local_task_id = threadIdx.x / BS; block_rank = threadIdx.x % BS;
    }

    for (uint64_t base = blockIdx.x * (uint64_t)tasks_per_cuda_block; base < n_logical_tasks; base += (uint64_t)gridDim.x * tasks_per_cuda_block) {
        uint64_t logical_tid = base + local_task_id;
        bool valid;
        uint64_t ctx_tid;
        if constexpr (BS > 1) { valid = true; ctx_tid = logical_tid; }
        else { valid = (logical_tid < n_logical_tasks && local_task_id < tasks_per_cuda_block); ctx_tid = valid ? logical_tid : 0; }
        LCtx ctx{allocator, executor, ctx_tid, block_rank};
        if constexpr (KArgs::n_dims > 1) { for (uint32_t d = 0; d < KArgs::n_dims; ++d) ctx.coord_sizes[d] = kargs.coord_sizes[d]; }
        if (valid) {
            run_typed_close_task<KArgs, ExecutorType>(
                kargs, ctx, local_args, logical_tid, block_rank, close_dest);
        }
    }
#ifdef ANDES_STATS
    // Evidence for the occupancy report (measuring-only): did any block actually
    // touch smem, and how many block-cycles did this config burn.
    if (threadIdx.x == 0)
        executor->stats_mark_typed_run(ExecutorType::TYPED_KIND_CLOSE_GRIDSTRIDE,
                                       blockDim.x, alloc_cap, allocator.was_used(),
                                       clock64() - _andes_t0);
#endif
}

// No-loop variant of typed_run_kernel for the block-cooperative (BlockSize>1,
// so blockDim==BS) close path when every logical task maps to its own CUDA block
// (n_logical_tasks <= gridDim.x). Dropping the grid-stride loop keeps base /
// n_logical_tasks / stride out of the live set across the inlined functor, which
// is what actually raises occupancy (see andes_database/TYPED_RUN_KERNEL_OPT.md;
// __launch_bounds__ can't help — the CDP+rdc link into FlowTask::run's 188-reg
// graph makes ptxas reject any maxregcount). launch_custom_kernel dispatches this
// only when eligible; semantics are identical to the loop's one-task-per-block
// mapping (close-forward still "logical task 0, rank 0 wins").
template<typename KArgs, typename ExecutorType>
__global__ void typed_run_close_blockwise(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks, void* close_dest) {
    ANDES_KOCC(1);
    ANDES_FPROF_SPAN(C_TYPED);
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS, ExecutorType, KArgs::n_dims>;

    const uint64_t logical_tid = blockIdx.x;   // one logical task per CUDA block
    if (logical_tid >= n_logical_tasks) return;

    extern __shared__ uint32_t smem[];
    // Capacity tracks the .smem<N>() launch reservation (see typed_run_kernel).
    constexpr uint32_t declared_smem = KArgs::task_path_type::declared_smem;
    const uint32_t alloc_cap =
        (declared_smem == flow_smem_unset) ? executor->smem_bytes : declared_smem;
    auto allocator = smem_allocator(&smem[0], alloc_cap);
#ifdef ANDES_STATS
    unsigned long long _andes_t0 = clock64();
#endif
    const uint32_t block_rank = threadIdx.x;   // blockDim.x == BS (BlockSize>1)
    LCtx ctx{allocator, executor, logical_tid, block_rank};
    if constexpr (KArgs::n_dims > 1) { for (uint32_t d = 0; d < KArgs::n_dims; ++d) ctx.coord_sizes[d] = kargs.coord_sizes[d]; }
    run_typed_close_task<KArgs, ExecutorType>(
        kargs, ctx, kargs.args, logical_tid, block_rank, close_dest);
#ifdef ANDES_STATS
    if (threadIdx.x == 0)
        executor->stats_mark_typed_run(ExecutorType::TYPED_KIND_CLOSE_BLOCKWISE,
                                       blockDim.x, alloc_cap, allocator.was_used(),
                                       clock64() - _andes_t0);
#endif
}


/// Dynamic-smem reservation for a wave / frontier launched by this flow: the flow's
/// declared size (.smem<N>(), incl. 0) when set, else the executor default.
/// Same rule as the typed kernels (eff_smem); a wave whose body never calls
/// ctx.allocate() can declare .smem<0>() and launch without the reservation.
template<typename TP>
__device__ __forceinline__ uint32_t wave_launch_smem(uint32_t executor_smem) {
    constexpr uint32_t declared = std::remove_reference_t<TP>::declared_smem;
    return declared == flow_smem_unset ? executor_smem : declared;
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_reduce_kernel(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks, uint32_t n_blocks_launched) {
    ANDES_KOCC(2);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t N_HOLDERS = HCT::num_holders;
    using reducer_wrapper_type = typename HCT::template holder_at<N_HOLDERS - 1>::lambda_type;
    using value_type = typename reducer_wrapper_type::value_type;
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS, ExecutorType, KArgs::n_dims>;

    // Detect the standalone-reduce case: the holder chain contains only the
    // reducer (no upstream transform fused in). This happens when an upstream
    // op (e.g. transform with mismatched block_size, or filter) creates a task
    // boundary, so the reduce kernel runs against per-task args directly.
    constexpr bool first_is_reducer = (N_HOLDERS == 1);

    extern __shared__ uint32_t smem[];
#if ANDES_REDUCE_USE_TREE
    value_type* reduce_buf = reinterpret_cast<value_type*>(smem);
    // Mode 3 needs only the accumulator + ticket here, but keeps the full
    // blockDim-sized scratch: shrinking it (32 B or 128 B) made skewed tricount
    // ~5% slower on d4067 (scheduling / L1-smem split), at no gain elsewhere.
    uint32_t reduce_smem_used = blockDim.x * sizeof(value_type);
    reduce_smem_used = ((reduce_smem_used - 1) / 16 + 1) * 16;
    auto allocator = smem_allocator((uint32_t*)((char*)smem + reduce_smem_used), executor->smem_bytes);
#else
    auto allocator = smem_allocator(&smem[0], executor->smem_bytes);
#endif
    auto local_args = kargs.args;
#if ANDES_REDUCE_USE_TREE == 3
    // block_acc_init: per-block shared accumulator + warp ticket for the
    // barrier-free combine at the end. One barrier here, at kernel start,
    // where every warp is still in lockstep.
    constexpr uint32_t ticket_off = ((sizeof(value_type) + 15) / 16) * 16;   // after the accumulator
    if constexpr (BS == 1 || BS >= 32) {   // multi-warp blocks only; sub-warp blocks commit directly
        if (threadIdx.x == 0) {
            reduce_buf[0] = reducer_wrapper_type::default_value();
            *reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(reduce_buf) + ticket_off) = 0u;
        }
        __syncthreads();
    }
#endif
#ifdef ANDES_STATS
    unsigned long long _andes_t0 = clock64();
#endif
    value_type local_accum = reducer_wrapper_type::default_value();
    uint32_t tasks_per_cuda_block = blockDim.x / BS;
    uint32_t local_task_id = threadIdx.x / BS;
    uint32_t block_rank = threadIdx.x % BS;

    for (uint64_t base = blockIdx.x * tasks_per_cuda_block; base < n_logical_tasks; base += gridDim.x * tasks_per_cuda_block) {
        uint64_t logical_tid = base + local_task_id;
        bool valid = (logical_tid < n_logical_tasks && local_task_id < tasks_per_cuda_block);
        if (valid) {
            LCtx ctx{allocator, executor, logical_tid, block_rank};
            if constexpr (KArgs::n_dims > 1) { for (uint32_t d = 0; d < KArgs::n_dims; ++d) ctx.coord_sizes[d] = kargs.coord_sizes[d]; }
            if constexpr (first_is_reducer) {
                // Standalone reduce: args already hold the per-task value(s).
                // Pull the value out directly and combine, without invoking the
                // reducer's operator() (which would atomically commit too early).
                if (block_rank == 0) {
                    auto val = local_args.template get<0>();
                    using val_t = std::decay_t<decltype(val)>;
                    if constexpr (is_device_future_ptr<val_t>::value) {
                        // A SUBFLOW / DEVICE_SUBFLOW continuation delivers its
                        // result as a DeviceFuture<...>* argument rather than a
                        // resolved value. Route through the shared unwrap_future
                        // chokepoint (ready-check + result deref) — the same
                        // helper apply_flattened_impl uses on the non-fast
                        // (member-operator) reduce path. The continuation only
                        // runs once FlowTask::ready() observes the future ready.
                        local_accum = reducer_wrapper_type::combine(
                            local_accum, unwrap_future(val).template get<0>());
                        free_consumed_device_future(val);
                    } else {
                        local_accum = reducer_wrapper_type::combine(local_accum, val);
                    }
                }
            } else {
                // Walk all holders [0, N-1). TRANSFORMs apply unconditionally;
                // FILTERs flip `alive` to false on rejection. The combine at
                // the end is gated on `alive` so filter-rejected tasks
                // contribute nothing — matching slow-path execute_chain.
                bool alive = true;
                auto result = run_holder_chain_filtered<0, N_HOLDERS - 1>(
                    kargs.holder_chain, ctx, local_args, alive);
                if (alive && block_rank == 0) {
                    // run_holder_chain_filtered's return type depends on what
                    // the last middle holder was:
                    //   TRANSFORM → CudaTuple<T> (legacy) or raw scalar T
                    //               (new auto-wrap)
                    //   FILTER    → ArgPack of the unchanged args (filter
                    //               doesn't transform the type), so extract
                    //               .get<0>() to pull the upstream value
                    using R = std::decay_t<decltype(result)>;
                    if constexpr (is_arg_pack_v<R>) {
                        local_accum = reducer_wrapper_type::combine(local_accum, result.template get<0>());
                    } else if constexpr (is_cuda_tuple<R>::value) {
                        local_accum = reducer_wrapper_type::combine(local_accum, result.template get<0>());
                    } else {
                        local_accum = reducer_wrapper_type::combine(local_accum, result);
                    }
                }
            }
        }
    }

#if ANDES_REDUCE_USE_TREE
    // Start each thread from its own register partial. NB: do NOT stage this through
    // reduce_buf[threadIdx.x] + __syncthreads + readback — that readback (read of
    // reduce_buf[0..255]) races with the per-warp partial writes below (write of
    // reduce_buf[0..num_warps)) since there is no barrier between them: warp 0's
    // lanes 1..7 read reduce_buf[1..7] while warps 1..7's leaders overwrite the same
    // slots. Benign on most schedules; corrupts the sum on Blackwell at high occupancy
    // (e.g. a flat ~1-edge/thread launch). Using the register value directly is
    // equivalent (val == what each thread would have written) and removes the hazard
    // plus one __syncthreads.
    value_type val = (block_rank == 0) ? local_accum : reducer_wrapper_type::default_value();

    auto combine = [](value_type a, value_type b) { return reducer_wrapper_type::combine(a, b); };
    // BS in [2,31]: whole block fits in one sub-warp tile. BS==1 launches at
    // ExecutorBlockSize (>=32) and falls into the multi-warp path.
    constexpr uint32_t tile_width = (BS >= 2 && BS < 32) ? BS : 32u;
    auto warp = cooperative_groups::tiled_partition<tile_width>(cooperative_groups::this_thread_block());
    val = cooperative_groups::reduce(warp, val, combine);

#if ANDES_REDUCE_USE_TREE == 2
    // Warp-level only: each tile leader commits its tile's partial (no block
    // barrier, no smem stage). 32x fewer commits than per-thread, while a long
    // or skewed warp never waits for the rest of its block.
    if (warp.thread_rank() == 0) {
        using reducer_type = std::decay_t<reducer_wrapper_type>;
        auto* meta = static_cast<ReducerMetadata<reducer_type>*>(kargs.reducer_ptr);
        reducer_wrapper_type::commit(&meta->reducer.accumulator, val);
    }
#elif ANDES_REDUCE_USE_TREE == 3
    // Barrier-free block combine: each warp leader commits its partial into a
    // per-block shared accumulator (the reducer's own atomic commit, on a
    // shared address), then takes a ticket; the LAST warp of the block commits
    // the block total globally. One global commit per block (like the tree)
    // and no warp ever waits for a slower warp (like warp-only).
    using reducer_type = std::decay_t<reducer_wrapper_type>;
    auto* meta = static_cast<ReducerMetadata<reducer_type>*>(kargs.reducer_ptr);
    if constexpr (tile_width < 32) {
        if (warp.thread_rank() == 0) reducer_wrapper_type::commit(&meta->reducer.accumulator, val);
    } else {
        // reduce_buf[0] = block accumulator, ticket right after it (16-byte
        // aligned); both initialised before the loop (block_acc_init above).
        unsigned int* ticket = reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(reduce_buf) + ticket_off);
        if (warp.thread_rank() == 0) {
            reducer_wrapper_type::commit(&reduce_buf[0], val);
            __threadfence_block();
            unsigned int t = atomicAdd(ticket, 1u);
            if (t == blockDim.x / 32 - 1) {
                // The fence orders this read after every warp's commit into
                // reduce_buf[0] (and is a compiler barrier). No volatile copy:
                // value_type may be a class type without a volatile copy ctor.
                __threadfence_block();
                value_type total = reduce_buf[0];
                reducer_wrapper_type::commit(&meta->reducer.accumulator, total);
            }
        }
    }
#else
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
#endif  // ANDES_REDUCE_USE_TREE == 2
#else
    if (block_rank == 0) {
        using reducer_type = std::decay_t<reducer_wrapper_type>;
        auto* meta = static_cast<ReducerMetadata<reducer_type>*>(kargs.reducer_ptr);
        reducer_wrapper_type::commit(&meta->reducer.accumulator, local_accum);
    }
#endif
#ifdef ANDES_STATS
    if (threadIdx.x == 0) {
#if ANDES_REDUCE_USE_TREE
        uint32_t _key_smem = reduce_smem_used + executor->smem_bytes;   // == launched total_smem
#else
        uint32_t _key_smem = executor->smem_bytes;
#endif
        // reduce always uses tree smem -> smem_used=true (the .smem<0>() lever
        // doesn't apply here; this row is for time attribution, not a warning).
        executor->stats_mark_typed_run(ExecutorType::TYPED_KIND_REDUCE,
                                       blockDim.x, _key_smem, /*smem_used=*/true,
                                       clock64() - _andes_t0);
    }
#endif
}

// ─────────────────────────────────────────────────────────────────────────────
// SCAN: single-pass decoupled look-back prefix scan over a [T|F]* SCAN [T|F]* CLOSE
// group (one typed kernel). Each logical task produces a value with the holders
// before the SCAN; the group receives (exclusive_prefix, value) for the holders
// after it. Filtered-out tasks contribute identity and skip the downstream.
//
// Tiles of block_size * IPT logical tasks take DYNAMIC tile ids (atomic counter),
// so every tile a block waits on is already running (no forward-progress hazard).
// Each tile publishes its aggregate, looks back over predecessors (waiting only on
// OTHER blocks' flags), then publishes its inclusive prefix. Flags are 64-bit words
// tagged with a per-launch value, so the scratch needs no clearing pass.
// ─────────────────────────────────────────────────────────────────────────────
struct ScanScratchHeader {
    unsigned int tile_ctr;        // dynamic tile id dispenser
    unsigned int exit_ctr;        // last exiting block releases the scratch
    unsigned long long tag;       // per-launch flag tag (low 2 bits clear)
    uint32_t n_tiles;
    uint32_t cached;              // 1 = andes_scan_cache buffer (release lock), 0 = private (free)
};
static __device__ unsigned long long andes_scan_launch_seq = 0;
// Reusable scan scratch: one cached buffer (grown on demand) claimed with a lock
// word; a scan that finds it busy (concurrent scans) uses a private allocation.
struct ScanScratchCache { void* ptr; unsigned long long bytes; unsigned int busy; unsigned int packed; };
static __device__ ScanScratchCache andes_scan_cache = {nullptr, 0ull, 0u, 0u};

#ifndef ANDES_SCAN_LB_PER_LANE
#define ANDES_SCAN_LB_PER_LANE 1     // predecessors per look-back lane per step (window = 32 x this; >1 measured no better)
#endif
// CUB's sm_90 scan look-back timing (fixed_delay_constructor_t<648, 1245>): for large
// grids, wait ~one L2 write latency before the first poll and back off between polls,
// so waiting warps do not compete with the tiles still streaming. Small grids spin.
#ifndef ANDES_SCAN_LB_FIRST_NS
#define ANDES_SCAN_LB_FIRST_NS 1245
#endif
#ifndef ANDES_SCAN_LB_RETRY_NS
#define ANDES_SCAN_LB_RETRY_NS 648
#endif
#ifndef ANDES_SCAN_LB_GRID_MIN
#define ANDES_SCAN_LB_GRID_MIN 500
#endif
#ifndef ANDES_LB_SLEEP_AFTER
#define ANDES_LB_SLEEP_AFTER 2       // failed look-back polls before __nanosleep back-off (huge = pure spin)
#endif
#ifndef ANDES_SCAN_ITEMS_4B
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define ANDES_SCAN_ITEMS_4B 16   // sm_100+: 24 items -> 105 regs (2 blocks/SM); 16 -> 78 regs, faster at every size (sm_120)
#else
#define ANDES_SCAN_ITEMS_4B 24
#endif
#endif
#ifndef ANDES_SCAN_PRODUCE_SPLIT
#define ANDES_SCAN_PRODUCE_SPLIT 1
#endif
#ifndef ANDES_SCAN_DOWN_SPLIT
#define ANDES_SCAN_DOWN_SPLIT 1
#endif
template<typename T>
__host__ __device__ constexpr uint32_t scan_items_per_thread() {
    return sizeof(T) >= 16 ? 4u : (sizeof(T) >= 8 ? 8u : (uint32_t)ANDES_SCAN_ITEMS_4B);   // tile buffer ~16 KB at 256 threads
}
__host__ __device__ inline uint64_t scan_align16(uint64_t x) { return (x + 15) & ~uint64_t(15); }

template<typename T>
__device__ __forceinline__ T scan_load_cg(const T* p) {
    // L2-coherent read of a value another SM published (bypass L1).
    static_assert(sizeof(T) % 4 == 0, "scan value_type size must be a multiple of 4 bytes");
    T out;
    const volatile uint32_t* src = reinterpret_cast<const volatile uint32_t*>(p);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
    for (uint32_t k = 0; k < sizeof(T) / 4; ++k) dst[k] = src[k];
    return out;
}

// 4-byte scan values are packed into the 64-bit status word with the flag.
template<typename T>
__host__ __device__ constexpr bool scan_packed_status() { return sizeof(T) == 4 && std::is_trivially_copyable_v<T>; }
template<typename T>
__device__ __forceinline__ uint32_t scan_bits32(const T& v) {
    if constexpr (sizeof(T) == 4) { uint32_t u; memcpy(&u, &v, 4); return u; } else { return 0u; }
}
template<typename T>
__device__ __forceinline__ T scan_from_bits32(uint32_t u) {
    T v{};
    if constexpr (sizeof(T) == 4) memcpy(&v, &u, 4);
    return v;
}

// Shared tile index with one pad word per 32 elements: blocked (t*IPT+k) and
// striped (j*BT+t) accesses both spread across the 32 banks.
__host__ __device__ __forceinline__ uint32_t scan_pad(uint32_t i) { return i + (i >> 5); }

__device__ __forceinline__ void scan_store_release(unsigned long long* p, unsigned long long v) {
    // Release store: the value written before it is visible to any acquirer of the flag.
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

/// Locate the (single) SCAN holder of a group; num_holders if absent.
template<typename HCT>
constexpr size_t scan_holder_index() {
    return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        size_t idx = HCT::num_holders;
        ((HCT::template holder_at<Is>::operation == operator_type::SCAN && idx == HCT::num_holders ? (idx = Is) : 0), ...);
        return idx;
    }(std::make_index_sequence<HCT::num_holders>{});
}

/// Eligibility: last holder CLOSE, exactly one SCAN, every other middle holder TRANSFORM/FILTER.
template<typename HCT>
constexpr bool chain_is_scan_close() {
    if constexpr (HCT::num_holders < 2) {
        return false;
    } else if constexpr (HCT::template holder_at<HCT::num_holders - 1>::operation != operator_type::CLOSE) {
        return false;
    } else {
        return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
            constexpr size_t n_scan = ((HCT::template holder_at<Is>::operation == operator_type::SCAN ? 1 : 0) + ... + 0);
            return n_scan == 1 &&
                   ((HCT::template holder_at<Is>::operation == operator_type::SCAN ||
                     is_typed_kernel_middle_op(HCT::template holder_at<Is>::operation)) && ...);
        }(std::make_index_sequence<HCT::num_holders - 1>{});
    }
}

// -DANDES_SCAN_DIAG: per-phase cycles of typed_scan_kernel summed over blocks
// (thread 0's view): [0] produce, [1] block scan, [2] look-back, [3] downstream+close, [4] blocks.
#ifdef ANDES_SCAN_DIAG
static __device__ unsigned long long andes_scan_diag[5];
#define ANDES_SCAN_DIAG_MARK(k) do { if (threadIdx.x == 0) { const long long _n = clock64(); atomicAdd(&andes_scan_diag[k], (unsigned long long)(_n - _scan_t)); _scan_t = _n; } } while (0)
#else
#define ANDES_SCAN_DIAG_MARK(k) ((void)0)
#endif
// No __launch_bounds__: capping registers fails to link (ptxas: entry "with max
// regcount of 64 calls function FlowTask..." that needs more) -- same constraint
// as every typed kernel that calls into non-inlined framework code.
template<typename KArgs, typename ExecutorType>
__global__ void typed_scan_kernel(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks,
                                  void* close_dest, ScanScratchHeader* scr, uint32_t user_smem) {
    ANDES_KOCC(3);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t N_HOLDERS = HCT::num_holders;
    constexpr size_t S = scan_holder_index<HCT>();
    constexpr size_t run_count = N_HOLDERS - 1;                       // last holder is CLOSE
    using reducer_t = typename HCT::template holder_at<S>::lambda_type;
    using T = typename reducer_t::value_type;
    constexpr uint32_t IPT = scan_items_per_thread<T>();
    constexpr uint32_t BS = KArgs::block_size;
    static_assert(BS == 1, ".scan() currently supports block size 1 only");
    using LCtx = LightCtx<BS, ExecutorType, KArgs::n_dims>;
    namespace cg = cooperative_groups;

    const uint32_t BT = blockDim.x;
    const uint32_t TILE = BT * IPT;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp_id = t >> 5, n_warps = BT >> 5;

    extern __shared__ uint32_t smem[];
    T* tilebuf = reinterpret_cast<T*>(smem);                          // TILE values (16B-aligned region)
    const uint32_t tile_bytes = (uint32_t)scan_align16((uint64_t)scan_pad(TILE) * sizeof(T));
    auto allocator = smem_allocator((uint32_t*)((char*)smem + tile_bytes), user_smem);
    __shared__ unsigned int s_tile;
    __shared__ T s_warp[32];
    __shared__ T s_prefix;
    __shared__ T s_thread_prefix[ExecutorType::ExecutorBlockSize];   // per-thread chunk offsets (blockDim == ExecutorBlockSize)

    unsigned long long* flags = reinterpret_cast<unsigned long long*>(reinterpret_cast<char*>(scr) + scan_align16(sizeof(ScanScratchHeader)));
    const uint32_t n_tiles = scr->n_tiles;
    T* agg  = reinterpret_cast<T*>(reinterpret_cast<char*>(flags) + scan_align16((uint64_t)n_tiles * 8));
    T* incl = reinterpret_cast<T*>(reinterpret_cast<char*>(agg) + scan_align16((uint64_t)n_tiles * sizeof(T)));
    const unsigned long long tag = scr->tag;

#ifdef ANDES_SCAN_DIAG
    long long _scan_t = clock64();
    if (t == 0) atomicAdd(&andes_scan_diag[4], 1ull);
#endif
    if (t == 0) s_tile = atomicAdd(&scr->tile_ctr, 1u);
    __syncthreads();
    const uint32_t tile = s_tile;
    const uint64_t base = (uint64_t)tile * TILE;
    auto local_args = kargs.args;
    auto combine = [](T a, T b) { return reducer_t::combine(a, b); };

    // 1. produce: striped logical tasks base + j*BT + t (coalesced user access)
    T v[IPT];
    uint32_t alive_mask = 0;
#pragma unroll
    for (uint32_t j = 0; j < IPT; ++j) {
        const uint64_t lt = base + (uint64_t)j * BT + t;
        T val = reducer_t::default_value();
        if (lt < n_logical_tasks) {
            LCtx ctx{allocator, executor, lt, 0};
            set_fanout_sizes(ctx, kargs);
            bool alive = true;
            if constexpr (S == 0) {
                val = (T)local_args.template get<0>();
            } else {
                auto r = run_holder_chain_filtered<0, S>(kargs.holder_chain, ctx, local_args, alive);
                using R = std::decay_t<decltype(r)>;
                if (alive) {
                    if constexpr (is_arg_pack_v<R> || is_cuda_tuple<R>::value) val = (T)r.template get<0>();
                    else val = (T)r;
                }
            }
            if (alive) alive_mask |= (1u << j);
            else val = reducer_t::default_value();
        }
        v[j] = val;
#if !ANDES_SCAN_PRODUCE_SPLIT
        tilebuf[scan_pad(j * BT + t)] = val;
#endif
    }
#if ANDES_SCAN_PRODUCE_SPLIT
    // Stage the tile only after every producer ran: a user functor reads through
    // generic pointers, which may alias shared memory, so a tile store between two
    // producers pins the next producer's global load behind it and the IPT loads
    // serialize (measured: produce ~21K cycles/block vs ~1.4K for the block scan).
#pragma unroll
    for (uint32_t j = 0; j < IPT; ++j) tilebuf[scan_pad(j * BT + t)] = v[j];
#endif
    __syncthreads();
    ANDES_SCAN_DIAG_MARK(0);

    // 2. block scan in tile order: each thread scans a blocked chunk, then warps/blocks
    // In-place chunk scan: tilebuf[scan_pad(t*IPT+k)] becomes the chunk-local exclusive
    // prefix (no per-thread IPT-sized array -> fewer registers, more resident blocks).
    T acc = reducer_t::default_value();
#pragma unroll
    for (uint32_t k = 0; k < IPT; ++k) { const T x = tilebuf[scan_pad(t * IPT + k)]; tilebuf[scan_pad(t * IPT + k)] = acc; acc = combine(acc, x); }
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    T inc = cg::inclusive_scan(warp, acc, combine);
    T excl_in_warp = warp.shfl_up(inc, 1);
    if (lane == 0) excl_in_warp = reducer_t::default_value();
    if (lane == 31) s_warp[warp_id] = inc;
    __syncthreads();
    if (warp_id == 0) {
        T w = (lane < n_warps) ? s_warp[lane] : reducer_t::default_value();
        T winc = cg::inclusive_scan(warp, w, combine);
        T wexc = warp.shfl_up(winc, 1);
        if (lane == 0) wexc = reducer_t::default_value();
        if (lane < n_warps) s_warp[lane] = wexc;                      // exclusive warp prefixes
        if (lane == n_warps - 1) s_prefix = winc;                     // block total (temporarily)
    }
    __syncthreads();
    const T block_total = s_prefix;
    // Per-thread chunk offsets: element idx's tile-local exclusive prefix is
    // combine(s_thread_prefix[idx / IPT], tilebuf[idx]) -- no second pass over the tile.
    s_thread_prefix[t] = combine(s_warp[warp_id], excl_in_warp);
    __syncthreads();
    ANDES_SCAN_DIAG_MARK(1);

    // 3. decoupled look-back (warp 0); waits only on other blocks' flags.
    //    4-byte values ride in the flag word ([epoch:30][flag:2][value:32]): one
    //    relaxed load per poll. Wider values keep a tagged flag word plus a value
    //    array (acquire poll, then the value).
    if (warp_id == 0) {
        T excl = reducer_t::default_value();
        constexpr bool packed = scan_packed_status<T>();
        auto publish = [&](uint32_t idx, unsigned long long fl, T v) {
            if constexpr (packed) {
                // value rides in the word: nothing else to order, so no release fence
                // (a gpu-scope release drains this thread's memory traffic first)
                const unsigned long long w = (tag << 34) | (fl << 32) | (unsigned long long)scan_bits32(v);
                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(&flags[idx]), "l"(w) : "memory");
            } else {
                if (fl == 2ull) incl[idx] = v; else agg[idx] = v;
                scan_store_release(&flags[idx], tag | fl);
            }
        };
        if (tile == 0) {
            if (lane == 0) publish(0, 2ull, block_total);
        } else {
            if (lane == 0) publish(tile, 1ull, block_total);         // aggregate first
            // Each lane inspects LBW consecutive predecessors per step (independent
            // loads in flight), so one L2 round trip covers 32*LBW tiles: the
            // inclusive-prefix frontier is what bounds throughput.
            constexpr uint32_t LBW = ANDES_SCAN_LB_PER_LANE;
            long long pred_base = (long long)tile - 1;
            bool done = false;
            const bool big_grid = gridDim.x >= ANDES_SCAN_LB_GRID_MIN;
            if (big_grid) __nanosleep(ANDES_SCAN_LB_FIRST_NS);
            while (!done) {
                // lane covers tiles pred_base - lane*LBW - j, j = 0 (nearest) .. LBW-1
                unsigned long long fw[LBW];
                bool ready[LBW];
#pragma unroll
                for (uint32_t j = 0; j < LBW; ++j) { fw[j] = 0ull; ready[j] = false; }
                unsigned spins = 0, ns = 32;
                while (true) {
                    bool all = true;
#pragma unroll
                    for (uint32_t j = 0; j < LBW; ++j) {
                        if (ready[j]) continue;
                        const long long pred = pred_base - (long long)(lane * LBW + j);
                        if (pred < 0) { ready[j] = true; fw[j] = ~0ull; continue; }   // virtual identity prefix
                        // Polls a word ONLY ever written by another block (tile `pred`'s
                        // warp 0), never by a lane of this warp: not the intra-warp
                        // owner/waiter pattern that needs RMW polling (RMW polls serialize
                        // every waiting tile on hot L2 lines, ~3x slower).
                        unsigned long long f;
                        if constexpr (packed) {
                            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(f) : "l"(&flags[pred]) : "memory");
                            ready[j] = (f >> 34) == tag && ((f >> 32) & 3ull) != 0ull;
                        } else {
                            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(f) : "l"(&flags[pred]) : "memory");
                            ready[j] = (f & ~3ull) == tag && (f & 3ull) != 0ull;
                        }
                        fw[j] = f;
                        all = all && ready[j];
                    }
                    if (all) break;
                    (void)spins; (void)ns;
                    if (big_grid) __nanosleep(ANDES_SCAN_LB_RETRY_NS); else __threadfence_block();
                }
                // lane-local fold, nearest entry first: stop at the nearest full prefix
                T lv = reducer_t::default_value();
                bool lane_incl = false;
#pragma unroll
                for (uint32_t j = 0; j < LBW; ++j) {
                    if (lane_incl) continue;
                    const long long pred = pred_base - (long long)(lane * LBW + j);
                    uint32_t flag; T val;
                    if (pred < 0) { flag = 2; val = reducer_t::default_value(); }
                    else if constexpr (packed) { flag = (uint32_t)((fw[j] >> 32) & 3ull); val = scan_from_bits32<T>((uint32_t)fw[j]); }
                    else { flag = (uint32_t)(fw[j] & 3ull); val = (flag == 2) ? scan_load_cg(&incl[pred]) : scan_load_cg(&agg[pred]); }
                    lv = combine(val, lv);                                 // entry j is EARLIER than entries < j
                    lane_incl = (flag == 2u);
                }
                const unsigned pref = __ballot_sync(0xffffffffu, lane_incl);
                const int stop = pref ? (__ffs(pref) - 1) : 31;          // nearest lane holding a full prefix
                // Order-preserving shuffle tree over lanes stop .. 0 (higher lane = earlier tiles).
                T x = (lane <= (uint32_t)stop) ? lv : reducer_t::default_value();
#pragma unroll
                for (uint32_t o = 1; o < 32; o <<= 1) {
                    const T y = warp.shfl_down(x, o);
                    if (lane + o < 32) x = combine(y, x);
                }
                excl = combine(warp.shfl(x, 0), excl);
                done = (pref != 0);
                pred_base -= 32 * (long long)LBW;
            }
            if (lane == 0) publish(tile, 2ull, combine(excl, block_total));
        }
        if (lane == 0) s_prefix = excl;
    }
    __syncthreads();
    ANDES_SCAN_DIAG_MARK(2);
    const T tile_prefix = s_prefix;

    // 4. downstream with (exclusive_prefix, value), then the close forward.
    //    Close forwards ONE surviving task's result. Electing it per block (lowest
    //    surviving index, shared atomicMin) keeps the global try_finalize CAS to at
    //    most one per block instead of one per element (64M CAS at 64M elements).
    using args_t = std::decay_t<decltype(local_args)>;
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    __shared__ unsigned int s_win;
    if (t == 0) s_win = 0xffffffffu;
    __syncthreads();
    bool have_first = false;
    unsigned int first_idx = 0xffffffffu;
    close_output first_result{};
#if ANDES_SCAN_DOWN_SPLIT
    // Read every element's prefix from the tile before any downstream functor
    // runs (same aliasing reason as the produce split: a user store through a
    // generic pointer would otherwise order each following shared load behind it).
    T ex[IPT];
#pragma unroll
    for (uint32_t j = 0; j < IPT; ++j) {
        const uint32_t idx = j * BT + t;
        ex[j] = combine(tile_prefix, combine(s_thread_prefix[idx / IPT], tilebuf[scan_pad(idx)]));
    }
#endif
#pragma unroll
    for (uint32_t j = 0; j < IPT; ++j) {
        const uint64_t lt = base + (uint64_t)j * BT + t;
        if (lt < n_logical_tasks && (alive_mask & (1u << j))) {
            const uint32_t idx = j * BT + t;
#if ANDES_SCAN_DOWN_SPLIT
            const T excl_j = ex[j];
#else
            const T excl_j = combine(tile_prefix, combine(s_thread_prefix[idx / IPT], tilebuf[scan_pad(idx)]));
#endif
            LCtx ctx{allocator, executor, lt, 0};
            set_fanout_sizes(ctx, kargs);
            bool alive = true;
            auto post_args = make_arg_pack(excl_j, v[j]);
            auto result = run_holder_chain_filtered<S + 1, run_count>(kargs.holder_chain, ctx, post_args, alive);
            if (alive && !have_first) {
                have_first = true; first_idx = j * BT + t;
                using Rr = std::decay_t<decltype(result)>;
                if constexpr (is_arg_pack_v<Rr>) first_result = result;
                else first_result = tuple_to_argpack(result);
            }
        }
    }
    if (close_dest != nullptr) {
        if (have_first) atomicMin(&s_win, first_idx);
        __syncthreads();
        if (have_first && first_idx == s_win) {
            auto* meta = static_cast<CloseMetadata<close_output>*>(kargs.reducer_ptr);
            if (meta != nullptr && meta->try_finalize())
                *static_cast<close_output*>(close_dest) = first_result;
        }
    }

    // 5. the last block to finish frees the scratch (every look-back is done by then)
    __syncthreads();
    ANDES_SCAN_DIAG_MARK(3);
    if (t == 0) {
        __threadfence();
        if (atomicAdd(&scr->exit_ctr, 1u) == n_tiles - 1) {
            if (scr->cached) atomicExch(&andes_scan_cache.busy, 0u);   // hand the cache back
            else andes::global_free(scr);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SORT: stable LSD radix sort (8-bit digits, 4 passes; 8 for 64-bit keys) of a [T|F]* SORT [T|F]* CLOSE
// group. Each logical task produces one 32-bit key (uint32 / int32 / float) with the
// holders before the SORT; the holders after it run once per surviving key, in any
// order, with (sorted_position, key) -- ctx.get_task_id() is the sorted position.
// Filtered-out tasks are dropped. Stable: equal keys keep logical-task order.
//
// n <= one tile: a single block produces, sorts in shared memory and runs the
// downstream (one kernel). Larger n: a produce kernel runs the upstream holders once,
// materializes keys and builds all four digit histograms; its last block scans them and
// tail-launches the four onesweep passes (dynamic tile ids, warp match_any ranking,
// per-digit decoupled look-back over epoch-tagged status words that only ever wait on
// OTHER blocks). The last pass runs the downstream holders on the sorted keys directly.
// ─────────────────────────────────────────────────────────────────────────────
#ifndef ANDES_SORT_BIG_MIN
#define ANDES_SORT_BIG_MIN (1ull << 32)   // n at or above which the 64-bit-count (BIG) radix kernels run; lower only to test them
#endif
#ifndef ANDES_SORT_IPT
#define ANDES_SORT_IPT 20
#endif
#ifndef ANDES_SORT_LB_SPINS
#define ANDES_SORT_LB_SPINS ANDES_LB_SLEEP_AFTER   // look-back polls before backing off
#endif
#ifndef ANDES_SORT_LB_MAXNS
#define ANDES_SORT_LB_MAXNS 512      // back-off cap (ns), doubling from 32
#endif
#ifndef ANDES_SORT_LB_ACQUIRE
#define ANDES_SORT_LB_ACQUIRE 0      // 1 = acquire polls (the count rides in the flag word, so relaxed is enough)
#endif
#ifndef ANDES_SORT_HIST_IPT
#define ANDES_SORT_HIST_IPT 8       // produce/histogram items per thread per tile (CUB: 8)
#endif
#ifndef ANDES_SORT_HIST_PARTS
#define ANDES_SORT_HIST_PARTS 1     // private histogram copies per block (CUB uses 8; on sm_120 the 32 KB smem cost more than the contention saved)
#endif
#ifndef ANDES_SORT_FUSED
#define ANDES_SORT_FUSED 1          // n > one tile: produce + 4 passes + downstream in ONE persistent grid
#endif
#ifndef ANDES_SORT_FUSED_MAX_TILES_PER_SM
// The fused grid carries user code of both ends (96 regs on sm_120 -> 2 blocks/SM vs 3 for
// the standalone passes), so past a few waves the multi-kernel path wins; crossover measured
// at ~7 tiles/SM on d4067 (6.3M keys: fused -18 us, 8.4M: +22 us).
#define ANDES_SORT_FUSED_MAX_TILES_PER_SM 7
#endif
#ifndef ANDES_SORT_FUSED_BPS
#define ANDES_SORT_FUSED_BPS 4      // fused grid = SMs x this (blocks that do not fit just find no work)
#endif
#ifndef ANDES_SORT_EARLY_LAUNCH
#define ANDES_SORT_EARLY_LAUNCH 1   // unfiltered sorts: issue the pass tail launches at produce start
#endif
// No __launch_bounds__ on the pass kernels: a DEVICE-launched grid whose kernel declares
// a max block size below 1024 gets a shared-memory config for ONE block per SM once its
// static smem is large (measured on sm_120: __launch_bounds__(256[,N]) + 23.5 KB -> 1
// block/SM vs 4 unbounded; host launches are unaffected). Passes were ~1.6x slower.
// An optional register cap goes through __maxnreg__ instead (0 = none).
#ifndef ANDES_SORT_PASS_MAXNREG
#define ANDES_SORT_PASS_MAXNREG 0
#endif
#ifndef ANDES_SORT_PASS_MAXNREG_KV
#define ANDES_SORT_PASS_MAXNREG_KV ANDES_SORT_PASS_MAXNREG
#endif
constexpr uint32_t sort_bt = 256;   // one thread per digit in the look-back / digit scans
constexpr uint32_t sort_radix = 256;
constexpr uint32_t sort_nw = sort_bt / 32;
constexpr uint32_t sort_ipt = ANDES_SORT_IPT;
constexpr uint32_t sort_tile = sort_bt * sort_ipt;
constexpr uint32_t sort_sbuf = sort_tile > sort_nw * sort_radix ? sort_tile : sort_nw * sort_radix;
static_assert(sort_ipt <= 32, "valid-item masks are 32-bit");

/// Order-preserving map of a key to uint32 / uint64 (and back). `wide` keys (64-bit)
/// sort in 8 passes over (lo, hi) words: lo digits in passes 0..3, hi digits in 4..7,
/// the other word moving with the key like a payload.
template<typename K> struct sort_key_traits { static constexpr bool supported = false; static constexpr bool wide = false; };
template<> struct sort_key_traits<unsigned int> {
    static constexpr bool supported = true;
    static constexpr bool wide = false;
    __device__ static uint32_t to(unsigned int k) { return k; }
    __device__ static unsigned int from(uint32_t u) { return u; }
};
template<> struct sort_key_traits<int> {
    static constexpr bool supported = true;
    static constexpr bool wide = false;
    __device__ static uint32_t to(int k) { return (uint32_t)k ^ 0x80000000u; }
    __device__ static int from(uint32_t u) { return (int)(u ^ 0x80000000u); }
};
template<> struct sort_key_traits<float> {
    static constexpr bool supported = true;
    static constexpr bool wide = false;
    __device__ static uint32_t to(float k) { const uint32_t u = __float_as_uint(k); return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u); }
    __device__ static float from(uint32_t u) { return __uint_as_float(u ^ ((u >> 31) ? 0x80000000u : 0xffffffffu)); }
};
template<typename U64> struct sort_key_traits_u64 {
    static constexpr bool supported = true;
    static constexpr bool wide = true;
    __device__ static uint64_t to(U64 k) { return (uint64_t)k; }
    __device__ static U64 from(uint64_t u) { return (U64)u; }
};
template<typename I64> struct sort_key_traits_i64 {
    static constexpr bool supported = true;
    static constexpr bool wide = true;
    __device__ static uint64_t to(I64 k) { return (uint64_t)k ^ 0x8000000000000000ull; }
    __device__ static I64 from(uint64_t u) { return (I64)(u ^ 0x8000000000000000ull); }
};
template<> struct sort_key_traits<unsigned long> : std::conditional_t<sizeof(unsigned long) == 8, sort_key_traits_u64<unsigned long>, sort_key_traits<void>> {};
template<> struct sort_key_traits<unsigned long long> : sort_key_traits_u64<unsigned long long> {};
template<> struct sort_key_traits<long> : std::conditional_t<sizeof(long) == 8, sort_key_traits_i64<long>, sort_key_traits<void>> {};
template<> struct sort_key_traits<long long> : sort_key_traits_i64<long long> {};
template<> struct sort_key_traits<double> {
    static constexpr bool supported = true;
    static constexpr bool wide = true;
    __device__ static uint64_t to(double k) {
        const uint64_t u = (uint64_t)__double_as_longlong(k);
        return u ^ ((u >> 63) ? 0xffffffffffffffffull : 0x8000000000000000ull);
    }
    __device__ static double from(uint64_t u) {
        return __longlong_as_double((long long)(u ^ ((u >> 63) ? 0x8000000000000000ull : 0xffffffffffffffffull)));
    }
};

/// Locate the (single) SORT holder of a group; num_holders if absent.
template<typename HCT>
constexpr size_t sort_holder_index() {
    return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        size_t idx = HCT::num_holders;
        ((HCT::template holder_at<Is>::operation == operator_type::SORT && idx == HCT::num_holders ? (idx = Is) : 0), ...);
        return idx;
    }(std::make_index_sequence<HCT::num_holders>{});
}
/// Eligibility: last holder CLOSE, exactly one SORT, every other middle holder TRANSFORM/FILTER.
template<typename HCT>
constexpr bool chain_is_sort_close() {
    if constexpr (HCT::num_holders < 2) {
        return false;
    } else if constexpr (HCT::template holder_at<HCT::num_holders - 1>::operation != operator_type::CLOSE) {
        return false;
    } else {
        return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
            constexpr size_t n_sort = ((HCT::template holder_at<Is>::operation == operator_type::SORT ? 1 : 0) + ... + 0);
            return n_sort == 1 &&
                   ((HCT::template holder_at<Is>::operation == operator_type::SORT ||
                     is_typed_kernel_middle_op(HCT::template holder_at<Is>::operation)) && ...);
        }(std::make_index_sequence<HCT::num_holders - 1>{});
    }
}

struct SortScratchHeader {
    unsigned int exit_ctr[9];       // produce kernel, passes 0..3 (0..7 for 64-bit keys)
    unsigned int tile_ctr[8];       // dynamic tile ids per pass
    uint32_t n;                     // logical tasks (keys produced)
    uint32_t n_alive;               // keys that passed the upstream filters
    uint32_t cached;                // 1 = andes_sort_cache buffer (release lock), 0 = private (free)
    uint32_t zero_status;           // fresh memory: the produce kernel clears the status words
    uint32_t epoch;                 // pass p tags its status words with epoch + p
    uint32_t payload;               // 1 = a 4-byte value rides with each key (vals[2] present)
    uint32_t wide;                  // 1 = 64-bit keys: hi words in khi[2], 8 passes, 8 x 256 digit counters
    // fused single-grid path (ANDES_SORT_FUSED): [0] produce chunk dispenser, [1] chunks
    // whose histogram is flushed, [2] digit offsets ready, [3..6] tiles done of passes 0..3,
    // [7] blocks exited
    unsigned int fz[8];
    // n >= 2^32 (the BIG kernels): 64-bit counts. n / n_alive above are unused then.
    uint32_t big;
    uint32_t pad_big;
    unsigned long long n64;
    unsigned long long n_alive64;
};
/// Sort-key wrappers: andes::desc(k) orders descending, andes::by(a, b) orders by a
/// then b. Both map to the same radix bits as a plain key (desc inverts them, by
/// packs two 32-bit keys into one 64-bit key), so they cost nothing extra beyond
/// by's 64-bit width. The stages after the sort receive the wrapper: desc_key<K>
/// converts to K, by_key has .first / .second.
template<typename K>
struct desc_key {
    K value;
    __host__ __device__ operator K() const { return value; }
};
template<typename K>
__host__ __device__ inline desc_key<K> desc(K k) { return desc_key<K>{k}; }

template<typename A, typename B>
struct by_key {
    A first;
    B second;
};
template<typename A, typename B>
__host__ __device__ inline by_key<A, B> by(A a, B b) { return by_key<A, B>{a, b}; }

template<typename K> struct sort_key_traits<desc_key<K>> {
    using base = sort_key_traits<K>;
    static constexpr bool supported = base::supported;
    static constexpr bool wide = base::wide;
    __device__ static auto to(desc_key<K> k) { return ~base::to(k.value); }
    template<typename U> __device__ static desc_key<K> from(U u) { return desc_key<K>{base::from(~u)}; }
};
template<typename A, typename B> struct sort_key_traits<by_key<A, B>> {
    static constexpr bool supported = sort_key_traits<A>::supported && sort_key_traits<B>::supported &&
                                      !sort_key_traits<A>::wide && !sort_key_traits<B>::wide;
    static_assert(supported, "andes::by(a, b): both keys must be 32-bit sort keys (unsigned int, int, float, or desc() of one)");
    static constexpr bool wide = true;
    __device__ static uint64_t to(by_key<A, B> k) {
        return ((uint64_t)(uint32_t)sort_key_traits<A>::to(k.first) << 32) | (uint32_t)sort_key_traits<B>::to(k.second);
    }
    __device__ static by_key<A, B> from(uint64_t u) {
        return by_key<A, B>{sort_key_traits<A>::from((uint32_t)(u >> 32)), sort_key_traits<B>::from((uint32_t)u)};
    }
};

struct SortBufs { uint32_t* ghist; uint32_t* goff; uint32_t* mask; uint32_t* keys[2]; uint32_t* vals[2]; uint32_t* khi[2]; unsigned long long* status;
                  unsigned long long* ghist64; unsigned long long* goff64; };   // BIG: 64-bit digit counters
/// Index / count type of the radix kernels: 32-bit below 2^32 keys, 64-bit for the BIG ones.
template<bool BIG> using sort_idx_t = std::conditional_t<BIG, unsigned long long, uint32_t>;
static __device__ unsigned int andes_sort_epoch = 0;
static __device__ ScanScratchCache andes_sort_cache = {nullptr, 0ull, 0u};

__host__ __device__ inline uint64_t sort_status_words(uint64_t n) { return ((n + sort_tile - 1) / sort_tile) * sort_radix; }
__host__ __device__ inline uint64_t sort_scratch_bytes(uint64_t n, bool payload, bool wide = false, bool big = false) {
    return scan_align16(sizeof(SortScratchHeader)) + 2 * (wide ? 8192 : 4096) * (big ? 2 : 1) + scan_align16((n + 31) / 32 * 4) +
           ((payload ? 4 : 2) + (wide ? 2 : 0)) * scan_align16(n * 4) + sort_status_words(n) * 8;
}
template<bool BIG = false>
__device__ inline SortBufs sort_bufs(SortScratchHeader* h) {
    char* p = reinterpret_cast<char*>(h) + scan_align16(sizeof(SortScratchHeader));
    const uint64_t n = BIG ? h->n64 : (uint64_t)h->n;
    SortBufs b;
    const uint32_t hist_bytes = (h->wide ? 8192u : 4096u) * (BIG ? 2u : 1u);
    b.ghist = reinterpret_cast<uint32_t*>(p); b.ghist64 = reinterpret_cast<unsigned long long*>(p); p += hist_bytes;
    b.goff = reinterpret_cast<uint32_t*>(p); b.goff64 = reinterpret_cast<unsigned long long*>(p); p += hist_bytes;
    b.mask = reinterpret_cast<uint32_t*>(p); p += scan_align16((n + 31) / 32 * 4);
    b.keys[0] = reinterpret_cast<uint32_t*>(p); p += scan_align16(n * 4);
    b.keys[1] = reinterpret_cast<uint32_t*>(p); p += scan_align16(n * 4);
    b.vals[0] = b.vals[1] = nullptr;
    if (h->payload) {
        b.vals[0] = reinterpret_cast<uint32_t*>(p); p += scan_align16(n * 4);
        b.vals[1] = reinterpret_cast<uint32_t*>(p); p += scan_align16(n * 4);
    }
    b.khi[0] = b.khi[1] = nullptr;
    if (h->wide) {
        b.khi[0] = reinterpret_cast<uint32_t*>(p); p += scan_align16(n * 4);
        b.khi[1] = reinterpret_cast<uint32_t*>(p); p += scan_align16(n * 4);
    }
    b.status = reinterpret_cast<unsigned long long*>(p);
    return b;
}
__device__ inline void sort_release_scratch(SortScratchHeader* scr) {
    if (scr->cached) atomicExch(&andes_sort_cache.busy, 0u);
    else andes::global_free(scr);
}
/// One thread: take the shared sort scratch (or a private one if a concurrent sort holds
/// it) for n keys, reset its counters, tag a fresh epoch and zero the digit histograms.
__device__ inline SortScratchHeader* sort_scratch_acquire(uint64_t n, bool payload, bool wide = false, bool big = false) {
    const uint64_t bytes = sort_scratch_bytes(n, payload, wide, big);
    SortScratchHeader* scr = nullptr;
    uint32_t cached = 0, fresh = 1;
    // BIG (n >= 2^32): a private buffer, never the cache (it would keep tens of GB alive)
    if (!big && atomicCAS(&andes_sort_cache.busy, 0u, 1u) == 0u) {     // own the cache
        __threadfence();
        if (andes_sort_cache.bytes < bytes) {                 // grow (rare: first / larger sort)
#ifndef ANDES_SORT_DEBUG_NO_CACHE_FREE
            if (andes_sort_cache.ptr) andes::global_free(andes_sort_cache.ptr);
#endif
            const unsigned long long cap = bytes + bytes / 4;
            andes_sort_cache.ptr = andes::global_malloc(cap);
            andes_sort_cache.bytes = andes_sort_cache.ptr ? cap : 0ull;
        } else {
            fresh = 0;
        }
        if (andes_sort_cache.ptr) { scr = static_cast<SortScratchHeader*>(andes_sort_cache.ptr); cached = 1; }
        else atomicExch(&andes_sort_cache.busy, 0u);
    }
    if (!scr) { scr = static_cast<SortScratchHeader*>(andes::global_malloc(bytes)); fresh = 1; }
    andes_assert(scr != nullptr, "sort: scratch allocation failed (", bytes, " bytes)\n");
    for (int i = 0; i < 9; ++i) scr->exit_ctr[i] = 0;
    for (int i = 0; i < 8; ++i) scr->tile_ctr[i] = 0;
    for (int i = 0; i < 8; ++i) scr->fz[i] = 0;
    scr->n = (uint32_t)n; scr->n_alive = 0; scr->cached = cached; scr->payload = payload ? 1u : 0u;
    scr->wide = wide ? 1u : 0u;
    scr->big = big ? 1u : 0u; scr->pad_big = 0; scr->n64 = n; scr->n_alive64 = 0;
    // pass p tags its status words with epoch + p: 8 tags per sort (64-bit keys use all 8)
    unsigned int ep = (atomicAdd(&andes_sort_epoch, 8u) + 8u) & 0x3ffffff8u;
    if (ep == 0) { ep = 8; fresh = 1; }                       // tag wrapped: clear stale words
    if (big) fresh = 1;                                       // BIG compares 28-bit tags: always start clean
    scr->epoch = ep; scr->zero_status = fresh;
    uint4* gh = reinterpret_cast<uint4*>(reinterpret_cast<char*>(scr) + scan_align16(sizeof(SortScratchHeader)));
    const int gh_words = (wide ? 512 : 256) * (big ? 2 : 1); // 4 (8) x 256 digit counters (64-bit when BIG)
    for (int i = 0; i < gh_words; ++i) gh[i] = make_uint4(0u, 0u, 0u, 0u);
    __threadfence();
    return scr;
}

// -DANDES_SORT_DIAG: per-kernel [first block start, last block end] globaltimer spans
// (k: 0 produce, 1..3 passes 0..2, 4 final pass, 5 single-block), for tuning only.
#ifdef ANDES_SORT_DIAG
static __device__ unsigned long long andes_sort_diag[12];
__device__ __forceinline__ unsigned long long sort_diag_now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define ANDES_SORT_DIAG_BEGIN(k) do { if (threadIdx.x == 0) atomicMin(&andes_sort_diag[2 * (k)], sort_diag_now()); } while (0)
#define ANDES_SORT_DIAG_END(k) do { if (threadIdx.x == 0) atomicMax(&andes_sort_diag[2 * (k) + 1], sort_diag_now()); } while (0)
// per-phase cycles summed over tiles of passes 0..2 (thread 0): [0] load+rank, [1] look-back, [2] stage, [3] scatter, [4] tiles
static __device__ unsigned long long andes_sort_phase[5];
#define ANDES_SORT_PH(k) do { if (threadIdx.x == 0 && p < 3) { const long long _n = clock64(); atomicAdd(&andes_sort_phase[k], (unsigned long long)(_n - _sort_t)); _sort_t = _n; } } while (0)
#else
#define ANDES_SORT_PH(k) ((void)0)
#define ANDES_SORT_DIAG_BEGIN(k) ((void)0)
#define ANDES_SORT_DIAG_END(k) ((void)0)
#endif

#ifdef ANDES_SORT_OCC
// debug: max simultaneously resident blocks per SM of the sort pass kernels
static __device__ unsigned int andes_sort_occ_cur[512], andes_sort_occ_max[512];
__device__ __forceinline__ uint32_t sort_smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
#define ANDES_SORT_OCC_ENTER() do { if (threadIdx.x == 0) { const uint32_t _s = sort_smid() & 511u; atomicMax(&andes_sort_occ_max[_s], atomicAdd(&andes_sort_occ_cur[_s], 1u) + 1u); } } while (0)
#define ANDES_SORT_OCC_EXIT() do { __syncthreads(); if (threadIdx.x == 0) atomicSub(&andes_sort_occ_cur[sort_smid() & 511u], 1u); } while (0)
#else
#define ANDES_SORT_OCC_ENTER() ((void)0)
#define ANDES_SORT_OCC_EXIT() ((void)0)
#endif
/// Tile input load: COH = coherent L2 load (data written earlier in the same grid, fused
/// path); otherwise a plain load (separate kernels: may take the read-only path).
template<bool COH> __device__ __forceinline__ uint32_t sort_ld(const uint32_t* p) {
    if constexpr (COH) return __ldcg(p); else return *p;
}
template<bool COH> __device__ __forceinline__ unsigned long long sort_ld(const unsigned long long* p) {
    if constexpr (COH) return __ldcg(p); else return *p;
}
template<bool BIG>
struct SortSmemT {
    uint32_t buf[sort_sbuf];        // warp digit histograms, then (aliased) the staged tile
    uint32_t doff[sort_radix];      // tile-local start of each digit run
    sort_idx_t<BIG> gbase[sort_radix];   // global position of this tile's first key of each digit
    uint32_t wsum[sort_nw];
    uint32_t tile;
    uint32_t tvalid;
};
using SortSmem = SortSmemT<false>;

/// doff[d] = tile-local exclusive start of digit d (block scan of the per-digit counts).
__device__ __forceinline__ void sort_digit_offsets(uint32_t cnt, uint32_t* doff, uint32_t* wsum) {
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    uint32_t x = cnt;
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) wsum[w] = x;
    __syncthreads();
    uint32_t pre = 0;
#pragma unroll
    for (uint32_t ww = 0; ww < sort_nw; ++ww) if (ww < w) pre += wsum[ww];
    doff[t] = pre + x - cnt;
    __syncthreads();
}
/// Early-counts ranking (CUB onesweep's RADIX_RANK_MATCH_EARLY_COUNTS_ANY):
///  1. per-warp digit histograms via fire-and-forget smem atomics (no dependency chain);
///  2. per digit (thread t): counts -> warp-exclusive -> tile count; `publish(cnt)` runs
///     here, BEFORE ranking, so successors' look-backs overlap this tile's ranking;
///  3. tile-local digit starts (block scan) folded into every warp's row;
///  4. ranks: per item, the digit group's leader does ONE returning atomicAdd on its
///     warp-private counter -- no read-modify-write chain, no __syncwarp between items.
///     Stable: a warp's row is only touched by that warp's leaders, in program order.
/// On return rank[k] is the final tile-local position and doff[] the digit starts.
template<bool ALL, typename Publish>
__device__ __forceinline__ uint32_t sort_rank_early(const uint32_t (&key)[sort_ipt], uint32_t valid, uint32_t shift,
                                                    uint32_t* buf, uint32_t* doff, uint32_t* wsum,
                                                    uint32_t (&rank)[sort_ipt], Publish&& publish) {
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    for (uint32_t i = t; i < sort_nw * sort_radix; i += sort_bt) buf[i] = 0;
    __syncthreads();
    uint32_t* wh = buf + w * sort_radix;
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k)
        if (ALL || ((valid >> k) & 1u)) atomicAdd(&wh[(key[k] >> shift) & 255u], 1u);
    __syncthreads();
    uint32_t cnt = 0;
#pragma unroll
    for (uint32_t ww = 0; ww < sort_nw; ++ww) { const uint32_t c = buf[ww * sort_radix + t]; buf[ww * sort_radix + t] = cnt; cnt += c; }
    publish(cnt);
    sort_digit_offsets(cnt, doff, wsum);                         // ends with __syncthreads
    const uint32_t start = doff[t];
#pragma unroll
    for (uint32_t ww = 0; ww < sort_nw; ++ww) buf[ww * sort_radix + t] += start;   // own column only
    __syncthreads();
    uint32_t lt; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) {
        const bool v = ALL || ((valid >> k) & 1u);
        const uint32_t d = (key[k] >> shift) & 255u;
        const uint32_t peers = __match_any_sync(0xffffffffu, ALL ? d : (v ? d : (0x100u | lane)));
        const int leader = __ffs(peers) - 1;                         // lowest lane: lane order inside the group
        uint32_t old = 0;
        if (v && lane == (uint32_t)leader) old = atomicAdd(&wh[d], __popc(peers));
        old = __shfl_sync(0xffffffffu, old, leader);
        rank[k] = old + __popc(peers & lt);
#if ANDES_SORT_RANK_SYNCWARP
        __syncwarp();
#endif
    }
    return cnt;
}

/// One onesweep tile of pass P: take a tile id, load, rank, look back per digit, and
/// stage the tile's keys in digit order in sm.buf. Returns the number of keys staged.
/// MASKED: pass 0 of a filtered chain (dead keys are dropped). Full tiles of an
/// unmasked pass take an all-valid path with no per-item checks.
/// BIG (n >= 2^32): 64-bit positions and counts; the status word then packs a 28-bit
/// tag, the 2-bit flag and a 34-bit count (at most 2^34 keys).
template<uint32_t P, bool MASKED, bool COH = false, bool BIG = false>
__device__ __forceinline__ uint32_t sort_onesweep_tile(SortSmemT<BIG>& sm, uint32_t tile, const uint32_t* __restrict__ src,
                                                       sort_idx_t<BIG> n_in,
                                                       const uint32_t* mask, const sort_idx_t<BIG>* goff,
                                                       unsigned long long* status, uint32_t epoch,
                                                       uint32_t (&rank)[sort_ipt], uint32_t& valid) {
    using idx_t = sort_idx_t<BIG>;
    constexpr uint32_t CB = BIG ? 34u : 32u;                     // count bits of a status word
    constexpr unsigned long long CMASK = (1ull << CB) - 1ull;
    constexpr uint32_t TSH = CB + 2u;                            // tag shift
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    constexpr uint32_t p = P;
    constexpr uint32_t shift = 8u * (P & 3u);                    // digit within the word (64-bit: passes 4..7 = hi word)
#ifdef ANDES_SORT_DIAG
    long long _sort_t = clock64();
    if (t == 0 && p < 3) atomicAdd(&andes_sort_phase[4], 1ull);
#endif
    const idx_t base = (idx_t)tile * sort_tile;                  // 32-bit: n < 2^32 (asserted at launch)
    const uint32_t span = n_in - base < (idx_t)sort_tile ? (uint32_t)(n_in - base) : sort_tile;
#ifdef ANDES_SORT_FORCE_SLOW
    const bool fast = false;                                     // debug: general path for every tile
#else
    const bool fast = !MASKED && span == sort_tile;              // block-uniform
#endif
    const uint32_t wbase = w * 32u * sort_ipt;
    unsigned long long* my = &status[(uint64_t)tile * sort_radix + t];
    const unsigned long long tagbits = (unsigned long long)(epoch & (BIG ? 0x0fffffffu : 0x3fffffffu)) << TSH;
    // count rides in the status word: relaxed publish (a release fence per digit
    // thread, 512 per tile, drains memory traffic for nothing)
    auto publish_aggregate = [&](uint32_t c) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(my), "l"(tagbits | ((tile == 0 ? 2ull : 1ull) << CB) | c) : "memory");
    };
    uint32_t key[sort_ipt];
    valid = 0;
    uint32_t cnt;
    if (fast) {
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) key[k] = sort_ld<COH>(&src[base + wbase + k * 32u + lane]);
        valid = 0xffffffffu;
        cnt = sort_rank_early<true>(key, valid, shift, sm.buf, sm.doff, sm.wsum, rank, publish_aggregate);
    } else {
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) {
            const uint32_t pos = wbase + k * 32u + lane;
            key[k] = 0;
            if (pos < span) {
                const idx_t g = base + pos;
                key[k] = sort_ld<COH>(&src[g]);
                if (!MASKED || ((sort_ld<COH>(&mask[g >> 5]) >> (uint32_t)(g & 31u)) & 1u)) valid |= 1u << k;
            }
        }
        cnt = sort_rank_early<false>(key, valid, shift, sm.buf, sm.doff, sm.wsum, rank, publish_aggregate);
    }
    if (t == sort_radix - 1) sm.tvalid = sm.doff[t] + cnt;
    ANDES_SORT_PH(0);
    idx_t excl = 0;
    if (tile != 0) {
        // Warp-converged look-back: every lane polls its own digit, but the warp
        // re-meets at __all_sync each round, so no lane can still be spinning when
        // its warp arrives at the barrier below. (A free-running per-lane loop let
        // diverged lanes lag past the block barriers on sm_90 -- racecheck caught
        // warps reading gbase[d] before lane d had written it -- even with a
        // __syncwarp after the loop.)
        long long pred = (long long)tile - 1;
        bool done = false;
        unsigned spins = 0, ns = 32;
        while (!__all_sync(0xffffffffu, done)) {
            if (!done) {
                unsigned long long s;
                const unsigned long long* q = &status[(uint64_t)pred * sort_radix + t];
#if ANDES_SORT_LB_ACQUIRE
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(s) : "l"(q) : "memory");
#else
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(s) : "l"(q) : "memory");
#endif
                if ((s >> TSH) == (tagbits >> TSH) && ((s >> CB) & 3ull) != 0ull) {
                    excl += (idx_t)(s & CMASK);
                    if (((s >> CB) & 3ull) == 2ull) done = true;
                    else { --pred; spins = 0; ns = 32; }
                } else if (++spins > ANDES_SORT_LB_SPINS) {
                    __nanosleep(ns); if (ns < ANDES_SORT_LB_MAXNS) ns <<= 1;
                }
            }
        }
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(my), "l"(tagbits | (2ull << CB) | (unsigned long long)(excl + cnt)) : "memory");
    }
    sm.gbase[t] = sort_ld<COH>(&goff[t]) + excl;
    __syncthreads();                                             // ranks done (buf free for staging), gbase visible
    ANDES_SORT_PH(1);
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) if (fast || ((valid >> k) & 1u)) sm.buf[rank[k]] = key[k];
    __syncthreads();
    ANDES_SORT_PH(2);
    return sm.tvalid;
}

/// Value phase of a tile (payload sorts): after the keys left sm.buf, stage this
/// thread's values at the keys' tile-local ranks, so value i of the staged tile pairs
/// with key i. Loads come from the same (striped) positions the keys were loaded from.
template<bool FAST, bool COH = false, typename SmT, typename IdxT>
__device__ __forceinline__ void sort_stage_values(SmT& sm, const uint32_t* __restrict__ srcv, IdxT base,
                                                  const uint32_t (&rank)[sort_ipt], uint32_t valid) {
    const uint32_t lane = threadIdx.x & 31u, wbase = (threadIdx.x >> 5) * 32u * sort_ipt;
    __syncthreads();                                              // staged keys consumed
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k)
        if (FAST || ((valid >> k) & 1u)) sm.buf[rank[k]] = sort_ld<COH>(&srcv[base + wbase + k * 32u + lane]);
    __syncthreads();
}

/// One tile of a middle pass 0..2 (no user code): keys[P&1] -> keys[(P+1)&1]; pass 0 of a
/// filtered chain (MASKED) drops the dead keys. Caller has set sm.tile = tile (block-uniform).
template<uint32_t P, bool MASKED, bool PAYLOAD, bool COH = false, bool WIDE = false, bool BIG = false>
__device__ __forceinline__ void sort_pass_tile(SortSmemT<BIG>& sm, const SortBufs& b, uint32_t tile, sort_idx_t<BIG> n_in, uint32_t epoch) {
    using idx_t = sort_idx_t<BIG>;
    // 64-bit keys: passes 0..3 take digits from the lo words (keys), 4..7 from the hi
    // words (khi); the other word moves with the key like a payload.
    constexpr bool HI = WIDE && P >= 4;
    uint32_t* const* dig = HI ? b.khi : b.keys;
    uint32_t rank[sort_ipt], valid;
    const sort_idx_t<BIG>* goff_p;
    if constexpr (BIG) goff_p = b.goff64 + P * sort_radix; else goff_p = b.goff + P * sort_radix;
    const uint32_t staged = sort_onesweep_tile<P, MASKED, COH, BIG>(sm, tile, dig[P & 1], n_in, b.mask,
                                                         goff_p, b.status, epoch, rank, valid);
#ifdef ANDES_SORT_CHECK_STAGE
    {   // debug: every staged key must sit inside its digit's run [doff[d], doff[d+1])
        __shared__ unsigned int s_bad;
        __shared__ unsigned int s_claim[sort_tile];
        if (threadIdx.x == 0) s_bad = 0;
        for (uint32_t i = threadIdx.x; i < sort_tile; i += sort_bt) s_claim[i] = 0;
        __syncthreads();
        {
            const bool fs = !MASKED && staged == sort_tile;
            for (uint32_t k = 0; k < sort_ipt; ++k)
                if (((valid >> k) & 1u) || (fs && false)) {
                    const uint32_t c = atomicAdd(&s_claim[rank[k] < sort_tile ? rank[k] : 0], 1u);
                    if ((c != 0 || rank[k] >= staged) && atomicAdd(&s_bad, 1u) < 2u)
                        printf("RANKBAD pass%u tile=%u blk=%u t=%u k=%u rank=%u claim=%u valid=%08x\n", P, sm.tile, blockIdx.x, threadIdx.x, k, rank[k], c, valid);
                }
        }
        __syncthreads();
        if (threadIdx.x == 0) s_bad = 0;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < staged; i += sort_bt) {
            const uint32_t kk = sm.buf[i], d = (kk >> (8u * (P & 3u))) & 255u;
            const uint32_t lo = sm.doff[d], hi = d == 255 ? sm.tvalid : sm.doff[d + 1];
            if (i < lo || i >= hi) {
                if (atomicAdd(&s_bad, 1u) < 2u)
                    printf("STAGEBAD pass%u tile=%u blk=%u i=%u key=%08x d=%u run=[%u,%u) staged=%u\n", P, sm.tile, blockIdx.x, i, kk, d, lo, hi, staged);
            }
        }
        __syncthreads();
    }
#endif
#ifdef ANDES_SORT_DIAG
    const long long _sc_t = clock64();
#endif
    uint32_t* dst = dig[(P + 1) & 1];
    constexpr uint32_t shift = 8u * (P & 3u);
    idx_t dpos[(PAYLOAD || WIDE) ? sort_ipt : 1];
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) {
        const uint32_t i = k * sort_bt + threadIdx.x;
        if (i < staged) {
            const uint32_t kk = sm.buf[i]; const uint32_t d = (kk >> shift) & 255u;
            const idx_t g = sm.gbase[d] + (i - sm.doff[d]);
            dst[g] = kk;
            if constexpr (PAYLOAD || WIDE) dpos[k] = g;
        }
    }
    if constexpr (WIDE) {                                          // the key's other word
        uint32_t* const* other = HI ? b.keys : b.khi;
        const idx_t base = (idx_t)sm.tile * sort_tile;
        const bool fast = !MASKED && staged == sort_tile;
        if (fast) sort_stage_values<true, COH>(sm, other[P & 1], base, rank, valid);
        else sort_stage_values<false, COH>(sm, other[P & 1], base, rank, valid);
        uint32_t* dsto = other[(P + 1) & 1];
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) {
            const uint32_t i = k * sort_bt + threadIdx.x;
            if (i < staged) dsto[dpos[k]] = sm.buf[i];
        }
    }
    if constexpr (PAYLOAD) {
        const idx_t base = (idx_t)sm.tile * sort_tile;
        const bool fast = !MASKED && staged == sort_tile;
        if (fast) sort_stage_values<true, COH>(sm, b.vals[P & 1], base, rank, valid);
        else sort_stage_values<false, COH>(sm, b.vals[P & 1], base, rank, valid);
        uint32_t* dstv = b.vals[(P + 1) & 1];
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) {
            const uint32_t i = k * sort_bt + threadIdx.x;
            if (i < staged) dstv[dpos[k]] = sm.buf[i];
        }
    }
#ifdef ANDES_SORT_DIAG
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&andes_sort_phase[3], (unsigned long long)(clock64() - _sc_t));
#endif
}

/// Middle pass 0..2 as its own grid (one tile per block).
template<typename ExecutorType, uint32_t P, bool MASKED, bool PAYLOAD, bool WIDE = false, bool BIG = false>
#if ANDES_SORT_PASS_MAXNREG
__global__ void __maxnreg__(PAYLOAD ? ANDES_SORT_PASS_MAXNREG_KV : ANDES_SORT_PASS_MAXNREG) sort_pass_kernel(SortScratchHeader* scr) {
#else
__global__ void sort_pass_kernel(SortScratchHeader* scr) {
#endif
    ANDES_KOCC(11);
    __shared__ SortSmemT<BIG> sm;
    constexpr uint32_t p = P;
    ANDES_SORT_DIAG_BEGIN(1 + p);
    ANDES_SORT_OCC_ENTER();
    const SortBufs b = sort_bufs<BIG>(scr);
    sort_idx_t<BIG> n_in;
    if constexpr (BIG) n_in = P == 0 ? scr->n64 : scr->n_alive64;
    else n_in = P == 0 ? scr->n : scr->n_alive;
    if (threadIdx.x == 0) sm.tile = atomicAdd(&scr->tile_ctr[P], 1u);
    __syncthreads();
    sort_pass_tile<P, MASKED, PAYLOAD, false, WIDE, BIG>(sm, b, sm.tile, n_in, scr->epoch + P);
    ANDES_SORT_DIAG_END(1 + p);
    ANDES_SORT_OCC_EXIT();
}

/// Tail-launch middle passes P .. LastP in order (pass 0 MASKED when M0).
template<typename ExecutorType, uint32_t P, uint32_t LastP, bool M0, bool PAYLOAD, bool WIDE, bool BIG = false>
__device__ __forceinline__ void sort_launch_passes(SortScratchHeader* scr, uint32_t tiles0, uint32_t tiles) {
    sort_pass_kernel<ExecutorType, P, (P == 0 && M0), PAYLOAD, WIDE, BIG><<<P == 0 ? tiles0 : tiles, sort_bt, 0, cudaStreamTailLaunch>>>(scr);
    if constexpr (P < LastP) sort_launch_passes<ExecutorType, P + 1, LastP, M0, PAYLOAD, WIDE, BIG>(scr, tiles0, tiles);
}

/// Close forward for the sort kernels: the lowest surviving sorted position in each block
/// competes (one try_finalize per block).
template<typename KArgs, typename CloseOutput, typename Idx>
__device__ __forceinline__ void sort_close_forward(KArgs& kargs, void* close_dest, bool have_first, Idx first_idx,
                                                   const CloseOutput& first_result, Idx* s_win) {
    if (close_dest == nullptr) return;
    if (have_first) atomicMin(s_win, first_idx);
    __syncthreads();
    if (have_first && first_idx == *s_win) {
        auto* meta = static_cast<CloseMetadata<CloseOutput>*>(kargs.reducer_ptr);
        if (meta != nullptr && meta->try_finalize()) *static_cast<CloseOutput*>(close_dest) = first_result;
    }
}

/// Type of the upstream result of holders [0, S) (pure type computation, unevaluated).
template<size_t S, typename HCT, typename LCtx, typename ArgsT>
struct UpstreamResult {
    using type = std::decay_t<decltype(run_holder_chain_filtered<0, S>(std::declval<HCT&>(), std::declval<LCtx&>(),
                                                                      std::declval<ArgsT&>(), std::declval<bool&>()))>;
};
template<typename HCT, typename LCtx, typename ArgsT>
struct UpstreamResult<0, HCT, LCtx, ArgsT> { using type = std::decay_t<ArgsT>; };
template<typename R> struct upstream_arity { static constexpr size_t value = 1; };
template<typename... Xs> struct upstream_arity<ArgPack<Xs...>> { static constexpr size_t value = sizeof...(Xs); };
template<typename... Xs> struct upstream_arity<CudaTuple<Xs...>> { static constexpr size_t value = sizeof...(Xs); };
template<typename R, size_t I, bool Tuple = (is_arg_pack_v<R> || is_cuda_tuple<R>::value)>
struct upstream_elem { using type = R; };
template<typename R, size_t I>
struct upstream_elem<R, I, true> { using type = std::decay_t<decltype(std::declval<R&>().template get<I>())>; };
template<typename T> struct type_identity_t_ { using type = T; };

/// Upstream result of holders [0, S): one key, or (key, value) for a payload sort.
struct sort_no_value {};
template<typename HCT, size_t S, typename LCtx, typename ArgsT>
struct SortKV {
    using R = typename UpstreamResult<S, HCT, LCtx, ArgsT>::type;
    static constexpr size_t n = upstream_arity<R>::value;
    static_assert(n == 1 || n == 2, ".sort(): the op before it must produce a key or a (key, value) pair");
    using key_type = typename upstream_elem<R, 0>::type;
    using value_type = typename std::conditional_t<n == 2, upstream_elem<R, 1>, type_identity_t_<sort_no_value>>::type;
    static constexpr bool has_value = (n == 2);
    static_assert(sort_key_traits<key_type>::supported,
                  ".sort() keys must be 32- or 64-bit integers or floating point: "
                  "unsigned int, int, float, uint64_t, int64_t or double");
    static constexpr bool wide = sort_key_traits<key_type>::wide;   // 64-bit key: 8 passes
    static_assert(!has_value || (sizeof(value_type) == 4 && std::is_trivially_copyable_v<value_type>),
                  ".sort() values must be 4-byte trivially copyable types");
};
template<typename V> __device__ __forceinline__ uint32_t sort_val_bits(const V& v) {
    if constexpr (sizeof(V) == 4) { uint32_t u; memcpy(&u, &v, 4); return u; } else { return 0u; }
}
template<typename V> __device__ __forceinline__ V sort_val_from(uint32_t u) {
    V v{};
    if constexpr (sizeof(V) == 4) memcpy(&v, &u, 4);
    return v;
}

/// Runs the upstream holders [0, S) for logical task lt; returns the mapped key and value bits.
/// 32-bit keys: uint2 (key, value). 64-bit keys: uint3 (key lo, value, key hi).
template<typename KArgs, typename LCtx, size_t S, typename ArgsT>
__device__ __forceinline__ auto sort_produce_one(KArgs& kargs, LCtx& ctx, ArgsT& local_args, bool& alive) {
    using KV = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, ArgsT>;
    using K = typename KV::key_type;
    using Bits = std::conditional_t<KV::wide, uint3, uint2>;
    auto mk = [](auto kb, uint32_t vb) -> Bits {
        if constexpr (KV::wide) return make_uint3((uint32_t)kb, vb, (uint32_t)((uint64_t)kb >> 32));
        else return make_uint2(kb, vb);
    };
    auto pack = [&](auto& r) -> Bits {
        using R = std::decay_t<decltype(r)>;
        if constexpr (is_arg_pack_v<R> || is_cuda_tuple<R>::value) {
            uint32_t vb = 0u;
            if constexpr (KV::has_value) vb = sort_val_bits(r.template get<1>());
            return mk(sort_key_traits<K>::to(r.template get<0>()), vb);
        } else {
            return mk(sort_key_traits<K>::to(r), 0u);
        }
    };
    if constexpr (S == 0) {
        return pack(local_args);
    } else {
        auto r = run_holder_chain_filtered<0, S>(kargs.holder_chain, ctx, local_args, alive);
        return alive ? pack(r) : Bits{};
    }
}

/// Runs the downstream holders on (pos, key[, value]) and tracks this thread's close candidate.
template<typename KArgs, typename LCtx, size_t S, size_t RunCount, typename KV, typename CloseOutput, typename KeyBits, typename Idx>
__device__ __forceinline__ void sort_downstream_one(KArgs& kargs, LCtx& ctx, uint64_t pos, KeyBits u, uint32_t vb,
                                                    bool& have_first, Idx& first_idx, CloseOutput& first_result) {
    using K = typename KV::key_type;
    bool alive = true;
    auto run = [&](auto post_args) {
        auto result = run_holder_chain_filtered<S + 1, RunCount>(kargs.holder_chain, ctx, post_args, alive);
        if (alive && !have_first) {
            have_first = true; first_idx = (Idx)pos;
            using Rr = std::decay_t<decltype(result)>;
            if constexpr (is_arg_pack_v<Rr>) first_result = result;
            else first_result = tuple_to_argpack(result);
        }
    };
    if constexpr (KV::has_value) run(make_arg_pack(pos, sort_key_traits<K>::from(u), sort_val_from<typename KV::value_type>(vb)));
    else run(make_arg_pack(pos, sort_key_traits<K>::from(u)));
}

/// n <= sort_tile: produce, sort and run the downstream in one block.
template<typename KArgs, typename ExecutorType>
__global__ void typed_sort_small_kernel(KArgs kargs, ExecutorType* executor, uint64_t n, void* close_dest, uint32_t user_smem) {
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = sort_holder_index<HCT>();
    constexpr size_t run_count = HCT::num_holders - 1;
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    __shared__ SortSmem sm;
    __shared__ unsigned int s_win;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    auto local_args = kargs.args;
    using args_t = std::decay_t<decltype(local_args)>;
    using KV = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, args_t>;
    constexpr bool PAYLOAD = KV::has_value;
    constexpr bool WIDE = KV::wide;
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    const uint32_t wbase = w * 32u * sort_ipt;
    if (t == 0) s_win = 0xffffffffu;
    ANDES_SORT_DIAG_BEGIN(5);
    uint32_t key[sort_ipt], rank[sort_ipt], valid = 0;
    uint32_t val[PAYLOAD ? sort_ipt : 1];
    uint32_t khi[WIDE ? sort_ipt : 1];                            // 64-bit keys: hi words
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) {
        const uint32_t pos = wbase + k * 32u + lane;
        key[k] = 0;
        if constexpr (PAYLOAD) val[k] = 0;
        if constexpr (WIDE) khi[k] = 0;
        if (pos < n) {
            LCtx ctx{allocator, executor, pos, 0};
            set_fanout_sizes(ctx, kargs);
            bool alive = true;
            const auto kv = sort_produce_one<KArgs, LCtx, S>(kargs, ctx, local_args, alive);
            key[k] = kv.x;
            if constexpr (PAYLOAD) val[k] = kv.y;
            if constexpr (WIDE) khi[k] = kv.z;
            if (alive) valid |= 1u << k;
        }
    }
    uint32_t n_alive = 0;
    constexpr uint32_t n_pass = WIDE ? 8u : 4u;
    for (uint32_t p = 0; p < n_pass; ++p) {
        uint32_t cnt;
        if constexpr (WIDE) {
            cnt = p < 4 ? sort_rank_early<false>(key, valid, 8u * (p & 3u), sm.buf, sm.doff, sm.wsum, rank, [](uint32_t) {})
                        : sort_rank_early<false>(khi, valid, 8u * (p & 3u), sm.buf, sm.doff, sm.wsum, rank, [](uint32_t) {});
        } else {
            cnt = sort_rank_early<false>(key, valid, 8u * p, sm.buf, sm.doff, sm.wsum, rank, [](uint32_t) {});
        }
        if (t == sort_radix - 1) sm.tvalid = sm.doff[t] + cnt;
        __syncthreads();
        n_alive = sm.tvalid;
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) if ((valid >> k) & 1u) sm.buf[rank[k]] = key[k];
        __syncthreads();
        const uint32_t old_valid = valid;
        valid = 0;
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) {
            const uint32_t pos = wbase + k * 32u + lane;
            key[k] = pos < n_alive ? sm.buf[pos] : 0u;
            if (pos < n_alive) valid |= 1u << k;
        }
        __syncthreads();
        if constexpr (WIDE) {
#pragma unroll
            for (uint32_t k = 0; k < sort_ipt; ++k) if ((old_valid >> k) & 1u) sm.buf[rank[k]] = khi[k];
            __syncthreads();
#pragma unroll
            for (uint32_t k = 0; k < sort_ipt; ++k) {
                const uint32_t pos = wbase + k * 32u + lane;
                khi[k] = pos < n_alive ? sm.buf[pos] : 0u;
            }
            __syncthreads();
        }
        if constexpr (PAYLOAD) {
#pragma unroll
            for (uint32_t k = 0; k < sort_ipt; ++k) if ((old_valid >> k) & 1u) sm.buf[rank[k]] = val[k];
            __syncthreads();
#pragma unroll
            for (uint32_t k = 0; k < sort_ipt; ++k) {
                const uint32_t pos = wbase + k * 32u + lane;
                val[k] = pos < n_alive ? sm.buf[pos] : 0u;
            }
            __syncthreads();
        }
    }
    bool have_first = false; uint32_t first_idx = 0xffffffffu; close_output first_result{};
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) {
        if ((valid >> k) & 1u) {
            const uint32_t pos = wbase + k * 32u + lane;
            LCtx ctx{allocator, executor, pos, 0};
            set_fanout_sizes(ctx, kargs);
            uint32_t vb = 0u;
            if constexpr (PAYLOAD) vb = val[k];
            if constexpr (WIDE)
                sort_downstream_one<KArgs, LCtx, S, run_count, KV>(kargs, ctx, pos, ((uint64_t)khi[k] << 32) | key[k], vb,
                                                                  have_first, first_idx, first_result);
            else
                sort_downstream_one<KArgs, LCtx, S, run_count, KV>(kargs, ctx, pos, key[k], vb, have_first, first_idx, first_result);
        }
    }
    sort_close_forward(kargs, close_dest, have_first, first_idx, first_result, &s_win);
    ANDES_SORT_DIAG_END(5);
}

/// Last pass (3): keys[1] sorted by the top digit, then the downstream holders on
/// (sorted_position, key). The last block releases the scratch.
template<typename KArgs, typename ExecutorType, bool BIG = false>
__global__ void typed_sort_final_kernel(KArgs kargs, ExecutorType* executor, SortScratchHeader* scr, void* close_dest, uint32_t user_smem) {
    ANDES_KOCC(12);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = sort_holder_index<HCT>();
    constexpr size_t run_count = HCT::num_holders - 1;
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using idx_t = sort_idx_t<BIG>;
    __shared__ SortSmemT<BIG> sm;
    __shared__ idx_t s_win;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    using args_t = std::decay_t<decltype(kargs.args)>;
    using KV = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, args_t>;
    constexpr bool PAYLOAD = KV::has_value;
    constexpr bool WIDE = KV::wide;
    constexpr uint32_t LAST = WIDE ? 7u : 3u;                    // last pass: top digit (of the hi word for 64-bit keys)
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    if (threadIdx.x == 0) s_win = ~idx_t(0);
    ANDES_SORT_DIAG_BEGIN(4);
    const SortBufs b = sort_bufs<BIG>(scr);
    idx_t n_alive; const idx_t* goff_last;
    if constexpr (BIG) { n_alive = scr->n_alive64; goff_last = b.goff64 + LAST * sort_radix; }
    else { n_alive = scr->n_alive; goff_last = b.goff + LAST * sort_radix; }
    uint32_t rank[sort_ipt], valid;
    if (threadIdx.x == 0) sm.tile = atomicAdd(&scr->tile_ctr[LAST], 1u);
    __syncthreads();
    const uint32_t staged = sort_onesweep_tile<LAST, false, false, BIG>(sm, sm.tile, WIDE ? b.khi[1] : b.keys[1], n_alive, nullptr,
                                                            goff_last, b.status, scr->epoch + LAST, rank, valid);
    uint32_t kreg[sort_ipt], vreg[PAYLOAD ? sort_ipt : 1], lreg[WIDE ? sort_ipt : 1];
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) { const uint32_t i = k * sort_bt + threadIdx.x; kreg[k] = i < staged ? sm.buf[i] : 0u; }
    if constexpr (WIDE) {                                        // the lo words, in the same order
        const idx_t base = (idx_t)sm.tile * sort_tile;
        if (staged == sort_tile) sort_stage_values<true>(sm, b.keys[1], base, rank, valid);
        else sort_stage_values<false>(sm, b.keys[1], base, rank, valid);
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) { const uint32_t i = k * sort_bt + threadIdx.x; lreg[k] = i < staged ? sm.buf[i] : 0u; }
    }
    if constexpr (PAYLOAD) {
        const idx_t base = (idx_t)sm.tile * sort_tile;
        if (staged == sort_tile) sort_stage_values<true>(sm, b.vals[1], base, rank, valid);
        else sort_stage_values<false>(sm, b.vals[1], base, rank, valid);
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) { const uint32_t i = k * sort_bt + threadIdx.x; vreg[k] = i < staged ? sm.buf[i] : 0u; }
    }
    bool have_first = false; idx_t first_idx = ~idx_t(0); close_output first_result{};
#pragma unroll
    for (uint32_t k = 0; k < sort_ipt; ++k) {
        const uint32_t i = k * sort_bt + threadIdx.x;
        if (i < staged) {
            const uint32_t kk = kreg[k]; const uint32_t d = kk >> 24;
            const uint64_t pos = (uint64_t)sm.gbase[d] + (i - sm.doff[d]);
            LCtx ctx{allocator, executor, pos, 0};
            set_fanout_sizes(ctx, kargs);
            uint32_t vb = 0u;
            if constexpr (PAYLOAD) vb = vreg[k];
            if constexpr (WIDE)
                sort_downstream_one<KArgs, LCtx, S, run_count, KV>(kargs, ctx, pos, ((uint64_t)kk << 32) | lreg[k], vb,
                                                                  have_first, first_idx, first_result);
            else
                sort_downstream_one<KArgs, LCtx, S, run_count, KV>(kargs, ctx, pos, kk, vb, have_first, first_idx, first_result);
        }
    }
    sort_close_forward(kargs, close_dest, have_first, first_idx, first_result, &s_win);
    __syncthreads();
    ANDES_SORT_DIAG_END(4);
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&scr->exit_ctr[LAST + 1], 1u) == gridDim.x - 1) sort_release_scratch(scr);
    }
}

/// Runs the upstream holders once per logical task, writes mapped keys + the alive mask,
/// and accumulates all four digit histograms. The last block scans them and tail-launches
/// the four passes (tail launches from one grid run in launch order, each after the last).
template<typename KArgs, typename ExecutorType, bool BIG = false>
__global__ void typed_sort_produce_kernel(KArgs kargs, ExecutorType* executor, uint64_t n, SortScratchHeader* scr,
                                          void* close_dest, uint32_t user_smem) {
    ANDES_KOCC(13);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = sort_holder_index<HCT>();
    // a FILTER before the SORT can kill keys: only then is the alive mask needed
    constexpr bool has_filter = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        return ((HCT::template holder_at<Is>::operation == operator_type::FILTER) || ... || false);
    }(std::make_index_sequence<S>{});
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using KV = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, std::decay_t<decltype(kargs.args)>>;
    constexpr bool PAYLOAD = KV::has_value;
    constexpr bool WIDE = KV::wide;
    constexpr uint32_t NP = WIDE ? 8u : 4u;                      // digit passes
    // Tail-launch passes 0 .. NP-2 (pass 0 MASKED when filtered) and the final pass, in order.
    auto launch_passes = [&](uint32_t tiles0, uint32_t tiles, auto masked0) {
        constexpr bool M0 = decltype(masked0)::value;
        sort_launch_passes<ExecutorType, 0, NP - 2, M0, PAYLOAD, WIDE, BIG>(scr, tiles0, tiles);
        typed_sort_final_kernel<KArgs, ExecutorType, BIG><<<tiles, sort_bt, user_smem, cudaStreamTailLaunch>>>(
            kargs, executor, scr, close_dest, user_smem);
    };
    // CUB-style private histogram copies: lane % PARTS picks the copy, so the 32 lanes
    // of a warp hit at most 32/PARTS-way contended counters per bin
    constexpr uint32_t PARTS = ANDES_SORT_HIST_PARTS;
    __shared__ uint32_t s_hist[NP * sort_radix * PARTS];
    using idx_t = sort_idx_t<BIG>;
    __shared__ idx_t s_wsum[sort_nw];
    __shared__ unsigned int s_last;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    auto local_args = kargs.args;
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    ANDES_SORT_DIAG_BEGIN(0);
    const SortBufs b = sort_bufs<BIG>(scr);
    if constexpr (!has_filter && ANDES_SORT_EARLY_LAUNCH) {
        // Unfiltered: every pass sorts all n keys, so the grids are known now. Issue the
        // four tail launches up front -- their device-launch cost (~10 us each, serial in
        // one thread) then overlaps this kernel instead of following its last block.
        // They still run in order, after this whole grid (incl. the offset scan) exits.
        if (blockIdx.x == 0 && t == 0) {
            const uint32_t tiles = (uint32_t)((n + sort_tile - 1) / sort_tile);
            launch_passes(tiles, tiles, std::false_type{});
        }
    }
    if (scr->zero_status) {
        const uint64_t words = sort_status_words(n);
        for (uint64_t i = (uint64_t)blockIdx.x * sort_bt + t; i < words; i += (uint64_t)gridDim.x * sort_bt) b.status[i] = 0ull;
    }
    for (uint32_t i = t; i < NP * sort_radix * PARTS; i += sort_bt) s_hist[i] = 0;
    __syncthreads();
    const uint32_t part = lane % PARTS;
    // HIPT items per thread per tile: all producers (and their loads) first, then the
    // histogram atomics -- one element per iteration left every load exposed.
    constexpr uint32_t HIPT = ANDES_SORT_HIST_IPT;
    for (uint64_t base = (uint64_t)blockIdx.x * sort_bt * HIPT; base < n; base += (uint64_t)gridDim.x * sort_bt * HIPT) {
        uint32_t u[HIPT];
        uint32_t uv[PAYLOAD ? HIPT : 1];
        uint32_t uh[WIDE ? HIPT : 1];             // 64-bit keys: hi words
        uint32_t live = 0;
        // Every producer first, then the key / value / mask stores: a global store
        // between two producers would order the next producer's (possibly aliasing)
        // user load behind it, serializing the HIPT loads (same fix as .scan()).
#pragma unroll
        for (uint32_t k = 0; k < HIPT; ++k) {
            const uint64_t lt = base + (uint64_t)k * sort_bt + t;     // warp-contiguous: one mask word per warp
            bool alive = false;
            u[k] = 0;
            if constexpr (PAYLOAD) uv[k] = 0;
            if constexpr (WIDE) uh[k] = 0;
            if (lt < n) {
                LCtx ctx{allocator, executor, lt, 0};
                set_fanout_sizes(ctx, kargs);
                alive = true;
                const auto kv = sort_produce_one<KArgs, LCtx, S>(kargs, ctx, local_args, alive);
                u[k] = kv.x;
                if constexpr (PAYLOAD) uv[k] = kv.y;
                if constexpr (WIDE) uh[k] = kv.z;
            }
            if (alive) live |= 1u << k;
        }
#pragma unroll
        for (uint32_t k = 0; k < HIPT; ++k) {
            const uint64_t lt = base + (uint64_t)k * sort_bt + t;
            if (lt < n) {
                b.keys[0][lt] = u[k];
                if constexpr (PAYLOAD) b.vals[0][lt] = uv[k];
                if constexpr (WIDE) b.khi[0][lt] = uh[k];
            }
            if constexpr (has_filter) {
                const unsigned am = __ballot_sync(0xffffffffu, (live >> k) & 1u);
                if (lane == 0 && lt < n) b.mask[lt >> 5] = am;
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < HIPT; ++k)
            if ((live >> k) & 1u) {
#pragma unroll
                for (uint32_t p = 0; p < 4; ++p) atomicAdd(&s_hist[(p * sort_radix + ((u[k] >> (8u * p)) & 255u)) * PARTS + part], 1u);
                if constexpr (WIDE) {
#pragma unroll
                    for (uint32_t p = 0; p < 4; ++p)
                        atomicAdd(&s_hist[((4 + p) * sort_radix + ((uh[k] >> (8u * p)) & 255u)) * PARTS + part], 1u);
                }
            }
    }
    __syncthreads();
    for (uint32_t i = t; i < NP * sort_radix; i += sort_bt) {
        uint32_t c = 0;
#pragma unroll
        for (uint32_t q = 0; q < PARTS; ++q) c += s_hist[i * PARTS + q];
        if constexpr (BIG) { if (c) atomicAdd(&b.ghist64[i], (unsigned long long)c); }
        else { if (c) atomicAdd(&b.ghist[i], c); }
    }
    __threadfence();
    __syncthreads();
    ANDES_SORT_DIAG_END(0);
    if (t == 0) s_last = (atomicAdd(&scr->exit_ctr[0], 1u) == gridDim.x - 1) ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // Last block: exclusive scan of each pass's histogram -> global digit offsets.
    idx_t total = 0;
    for (uint32_t p = 0; p < NP; ++p) {
        idx_t v;
        if constexpr (BIG) v = __ldcg(&b.ghist64[p * sort_radix + t]); else v = __ldcg(&b.ghist[p * sort_radix + t]);
        idx_t x = v;
#pragma unroll
        for (uint32_t o = 1; o < 32; o <<= 1) { const idx_t y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) s_wsum[w] = x;
        __syncthreads();
        idx_t pre = 0, all = 0;
#pragma unroll
        for (uint32_t ww = 0; ww < sort_nw; ++ww) { if (ww < w) pre += s_wsum[ww]; all += s_wsum[ww]; }
        if constexpr (BIG) b.goff64[p * sort_radix + t] = pre + x - v; else b.goff[p * sort_radix + t] = pre + x - v;
        if (p == 0) total = all;
        __syncthreads();
    }
    if (t == 0) {
        if constexpr (BIG) scr->n_alive64 = total; else scr->n_alive = total;
        __threadfence();
        if (!has_filter && ANDES_SORT_EARLY_LAUNCH) {
            // passes already queued at kernel start
        } else if (total == 0) {
            sort_release_scratch(scr);                 // everything filtered: no downstream, no forward
        } else {
            const uint32_t tiles0 = (uint32_t)((n + sort_tile - 1) / sort_tile);
            const uint32_t tiles = (uint32_t)(((uint64_t)total + sort_tile - 1) / sort_tile);
            launch_passes(tiles0, tiles, std::integral_constant<bool, has_filter>{});
        }
    }
}


// ── Fused sort: one persistent grid instead of produce + 4 tail-launched passes ─────────
// Every device launch costs ~5 us of launch API inside the launching thread plus a grid
// drain/start (~5-10 us), on the critical path of small/medium sorts. Here the phases are
// separated by in-grid completion barriers instead. Deadlock-free for ANY grid size and
// residency: all work (produce chunks, pass tiles) is claimed from atomic dispensers only by
// running blocks, and each barrier waits for CLAIMED work to finish -- never for blocks to
// arrive -- so a waiting block only ever waits on running blocks, and a block that starts
// late finds the work gone and falls through. Data written earlier in the grid is read with
// coherent (L2) loads (__ldcg) and published cooperative-groups style (fence + atomic,
// acquire poll + fence).
__device__ __forceinline__ void sort_fz_publish(unsigned int* c, unsigned int v) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(c, v); }
}
__device__ __forceinline__ void sort_fz_wait(const unsigned int* c, unsigned int target) {
    if (threadIdx.x == 0) {
        unsigned int v, ns = 32;
        while (true) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
            if (v >= target) break;
            __nanosleep(ns); if (ns < 256) ns <<= 1;
        }
        __threadfence();
    }
    __syncthreads();
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_sort_fused_kernel(KArgs kargs, ExecutorType* executor, uint64_t n, SortScratchHeader* scr,
                                        void* close_dest, uint32_t user_smem) {
    ANDES_KOCC(10);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = sort_holder_index<HCT>();
    constexpr size_t run_count = HCT::num_holders - 1;
    constexpr bool has_filter = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        return ((HCT::template holder_at<Is>::operation == operator_type::FILTER) || ... || false);
    }(std::make_index_sequence<S>{});
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using args_t = std::decay_t<decltype(kargs.args)>;
    using KV = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, args_t>;
    constexpr bool PAYLOAD = KV::has_value;
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    constexpr uint32_t PARTS = ANDES_SORT_HIST_PARTS;
    constexpr uint32_t HIPT = ANDES_SORT_HIST_IPT;
    constexpr uint32_t CHUNK = sort_bt * HIPT;
    static_assert(4 * sort_radix * PARTS <= sort_sbuf, "fused sort: histograms alias the tile buffer");
    __shared__ SortSmem sm;
    __shared__ unsigned int s_next, s_win, s_last;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    auto local_args = kargs.args;
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    const SortBufs b = sort_bufs(scr);
    if (t == 0) s_win = 0xffffffffu;

    // ---- phase 1: produce (dynamic chunks) + digit histograms -----------------------------
    ANDES_SORT_DIAG_BEGIN(0);
    uint32_t* s_hist = sm.buf;
    for (uint32_t i = t; i < 4 * sort_radix * PARTS; i += sort_bt) s_hist[i] = 0;
    const uint32_t part = lane % PARTS;
    const uint32_t n_chunks = (uint32_t)((n + CHUNK - 1) / CHUNK);
    const uint64_t status_words = scr->zero_status ? sort_status_words(n) : 0ull;
    const uint64_t zper = (status_words + n_chunks - 1) / n_chunks;
    uint32_t my_chunks = 0;
    while (true) {
        __syncthreads();                                         // s_next reuse + s_hist init visible
        if (t == 0) s_next = atomicAdd(&scr->fz[0], 1u);
        __syncthreads();
        const uint32_t c = s_next;
        if (c >= n_chunks) break;
        ++my_chunks;
        for (uint64_t i = (uint64_t)c * zper + t; i < (uint64_t)(c + 1) * zper && i < status_words; i += sort_bt) b.status[i] = 0ull;
        const uint64_t base = (uint64_t)c * CHUNK;
        uint32_t u[HIPT];
        uint32_t uv[PAYLOAD ? HIPT : 1];
        uint32_t live = 0;
        // Every producer first, then the key / value / mask stores: a global store
        // between two producers would order the next producer's (possibly aliasing)
        // user load behind it, serializing the HIPT loads (same fix as .scan()).
#pragma unroll
        for (uint32_t k = 0; k < HIPT; ++k) {
            const uint64_t lt = base + (uint64_t)k * sort_bt + t;     // warp-contiguous: one mask word per warp
            bool alive = false;
            u[k] = 0;
            if constexpr (PAYLOAD) uv[k] = 0;
            if (lt < n) {
                LCtx ctx{allocator, executor, lt, 0};
                set_fanout_sizes(ctx, kargs);
                alive = true;
                const uint2 kv = sort_produce_one<KArgs, LCtx, S>(kargs, ctx, local_args, alive);
                u[k] = kv.x;
                if constexpr (PAYLOAD) uv[k] = kv.y;
            }
            if (alive) live |= 1u << k;
        }
#pragma unroll
        for (uint32_t k = 0; k < HIPT; ++k) {
            const uint64_t lt = base + (uint64_t)k * sort_bt + t;
            if (lt < n) {
                b.keys[0][lt] = u[k];
                if constexpr (PAYLOAD) b.vals[0][lt] = uv[k];
            }
            if constexpr (has_filter) {
                const unsigned am = __ballot_sync(0xffffffffu, (live >> k) & 1u);
                if (lane == 0 && lt < n) b.mask[lt >> 5] = am;
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < HIPT; ++k)
            if ((live >> k) & 1u) {
#pragma unroll
                for (uint32_t p = 0; p < 4; ++p) atomicAdd(&s_hist[(p * sort_radix + ((u[k] >> (8u * p)) & 255u)) * PARTS + part], 1u);
            }
    }
    if (my_chunks) {
        for (uint32_t i = t; i < 4 * sort_radix; i += sort_bt) {
            uint32_t cnt = 0;
#pragma unroll
            for (uint32_t q = 0; q < PARTS; ++q) cnt += s_hist[i * PARTS + q];
            if (cnt) atomicAdd(&b.ghist[i], cnt);
        }
        __threadfence();
        __syncthreads();
        if (t == 0) s_last = (atomicAdd(&scr->fz[1], my_chunks) + my_chunks == n_chunks) ? 1u : 0u;
        __syncthreads();
        ANDES_SORT_DIAG_END(0);
        if (s_last) {                                            // the block that completed the histograms
            __threadfence();
            uint32_t total = 0;
            for (uint32_t p = 0; p < 4; ++p) {
                const uint32_t v = __ldcg(&b.ghist[p * sort_radix + t]);
                uint32_t x = v;
#pragma unroll
                for (uint32_t o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
                if (lane == 31) sm.wsum[w] = x;
                __syncthreads();
                uint32_t pre = 0, all = 0;
#pragma unroll
                for (uint32_t ww = 0; ww < sort_nw; ++ww) { if (ww < w) pre += sm.wsum[ww]; all += sm.wsum[ww]; }
                b.goff[p * sort_radix + t] = pre + x - v;
                if (p == 0) total = all;
                __syncthreads();
            }
            if (t == 0) scr->n_alive = total;
            sort_fz_publish(&scr->fz[2], 1u);
        }
    }
    sort_fz_wait(&scr->fz[2], 1u);                               // digit offsets + n_alive ready
    const uint32_t n_alive = __ldcg(&scr->n_alive);
    const uint32_t tiles0 = (uint32_t)((n + sort_tile - 1) / sort_tile);
    const uint32_t tiles = (uint32_t)(((uint64_t)n_alive + sort_tile - 1) / sort_tile);

    // ---- phase 2: passes 0..2 -----------------------------------------------------------
    auto run_pass = [&](auto pc, uint32_t n_in, uint32_t ntiles) {
        constexpr uint32_t P = decltype(pc)::value;
        ANDES_SORT_DIAG_BEGIN(1 + P);
        uint32_t done = 0;
        while (true) {
            __syncthreads();                                     // previous tile's smem reads done
            if (t == 0) { s_next = atomicAdd(&scr->tile_ctr[P], 1u); sm.tile = s_next; }
            __syncthreads();
            const uint32_t tile = s_next;
            if (tile >= ntiles) break;
            sort_pass_tile<P, P == 0 && has_filter, PAYLOAD, true>(sm, b, tile, n_in, scr->epoch + P);
            ++done;
        }
        if (done) sort_fz_publish(&scr->fz[3 + P], done);
        ANDES_SORT_DIAG_END(1 + P);
        sort_fz_wait(&scr->fz[3 + P], ntiles);                   // pass P fully scattered
    };
    run_pass(std::integral_constant<uint32_t, 0>{}, (uint32_t)n, tiles0);
    run_pass(std::integral_constant<uint32_t, 1>{}, n_alive, tiles);
    run_pass(std::integral_constant<uint32_t, 2>{}, n_alive, tiles);

    // ---- phase 3: pass 3 + downstream ----------------------------------------------------
    ANDES_SORT_DIAG_BEGIN(4);
    bool have_first = false; uint32_t first_idx = 0xffffffffu; close_output first_result{};
    while (true) {
        __syncthreads();
        if (t == 0) { s_next = atomicAdd(&scr->tile_ctr[3], 1u); sm.tile = s_next; }
        __syncthreads();
        const uint32_t tile = s_next;
        if (tile >= tiles) break;
        uint32_t rank[sort_ipt], valid;
        const uint32_t staged = sort_onesweep_tile<3, false, true>(sm, tile, b.keys[1], n_alive, nullptr, b.goff + 3 * sort_radix,
                                                             b.status, scr->epoch + 3, rank, valid);
        uint32_t kreg[sort_ipt], vreg[PAYLOAD ? sort_ipt : 1];
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) { const uint32_t i = k * sort_bt + t; kreg[k] = i < staged ? sm.buf[i] : 0u; }
        if constexpr (PAYLOAD) {
            const uint32_t vbase = tile * sort_tile;
            if (staged == sort_tile) sort_stage_values<true, true>(sm, b.vals[1], vbase, rank, valid);
            else sort_stage_values<false, true>(sm, b.vals[1], vbase, rank, valid);
#pragma unroll
            for (uint32_t k = 0; k < sort_ipt; ++k) { const uint32_t i = k * sort_bt + t; vreg[k] = i < staged ? sm.buf[i] : 0u; }
        }
#pragma unroll
        for (uint32_t k = 0; k < sort_ipt; ++k) {
            const uint32_t i = k * sort_bt + t;
            if (i < staged) {
                const uint32_t kk = kreg[k]; const uint32_t d = kk >> 24;
                const uint64_t pos = (uint64_t)sm.gbase[d] + (i - sm.doff[d]);
                LCtx ctx{allocator, executor, pos, 0};
                set_fanout_sizes(ctx, kargs);
                uint32_t vb = 0u;
                if constexpr (PAYLOAD) vb = vreg[k];
                sort_downstream_one<KArgs, LCtx, S, run_count, KV>(kargs, ctx, pos, kk, vb, have_first, first_idx, first_result);
            }
        }
    }
    sort_close_forward(kargs, close_dest, have_first, first_idx, first_result, &s_win);
    __syncthreads();
    ANDES_SORT_DIAG_END(4);
    if (t == 0) {
        __threadfence();
        if (atomicAdd(&scr->fz[7], 1u) == gridDim.x - 1) sort_release_scratch(scr);   // every block has passed every phase
    }
}

#include <andes/core/sort_cmp_kernels.cuh>

// ─────────────────────────────────────────────────────────────────────────────
// REDUCE_BY_KEY: hash aggregation of a [T|F]* REDUCE_BY_KEY [T|F]* CLOSE group.
// The holders before it produce (key, value) per logical task (32-bit key:
// unsigned int / int / float, hashed by bits); values with equal keys are folded
// with the reducer (identity / combine / atomic commit, as for .reduce()). The
// holders after it run once per distinct key with (key, reduced_value);
// ctx.get_task_id() there is a dense index in [0, #keys) in unspecified order.
//
//   produce : runs the upstream holders once; each block pre-aggregates its tile
//             in a shared-memory table (bounded linear probing, the reducer's
//             commit on shared memory) and spills what does not fit, then writes
//             its M_b partial pairs into one contiguous span of a pair buffer.
//   (last produce block) sizes the global table from M = sum M_b and tail-launches
//   clear -> insert (commit the M pairs into the global table) -> compact+downstream.
// Pre-aggregation makes repeated keys cost one global atomic per block, and sizing
// from M (not n) keeps the table small when keys repeat.
// ─────────────────────────────────────────────────────────────────────────────
#ifndef ANDES_RBK_IPT
#define ANDES_RBK_IPT 8              // items per thread of a produce tile (tile = 256 x this)
#endif
#ifndef ANDES_RBK_BLOCKS_PER_SM
#define ANDES_RBK_BLOCKS_PER_SM 4    // persistent produce blocks per SM (each streams many tiles)
#endif
#ifndef ANDES_RBK_SORT
#define ANDES_RBK_SORT 1             // high-cardinality input: sort the partial pairs instead of hashing them
#endif
#ifndef ANDES_RBK_SORT_MIN_DISTINCT
#define ANDES_RBK_SORT_MIN_DISTINCT (1u << 22)   // estimated distinct keys at or above which the sort path is used
#endif
#ifndef ANDES_RBK_PASS_THROUGH
#define ANDES_RBK_PASS_THROUGH 1     // a block whose smem table keeps overflowing stops pre-aggregating
#endif
#ifndef ANDES_RBK_SMEM_SLOTS
#define ANDES_RBK_SMEM_SLOTS 2048    // per-block pre-aggregation table (power of two)
#endif
constexpr uint32_t rbk_bt = 256;
constexpr uint32_t rbk_empty = 0xffffffffu;
static_assert((ANDES_RBK_SMEM_SLOTS & (ANDES_RBK_SMEM_SLOTS - 1)) == 0, "ANDES_RBK_SMEM_SLOTS must be a power of two");
// Wide values halve the tile and table so the produce kernel stays under 48 KB of static smem.
template<typename V> __host__ __device__ constexpr uint32_t rbk_tile_for() { return rbk_bt * (sizeof(V) <= 4 ? ANDES_RBK_IPT : ANDES_RBK_IPT / 2); }
template<typename V> __host__ __device__ constexpr uint32_t rbk_slots_for() { return sizeof(V) <= 4 ? ANDES_RBK_SMEM_SLOTS : ANDES_RBK_SMEM_SLOTS / 2; }

/// Locate the (single) REDUCE_BY_KEY holder of a group; num_holders if absent.
template<typename HCT>
constexpr size_t rbk_holder_index() {
    return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        size_t idx = HCT::num_holders;
        ((HCT::template holder_at<Is>::operation == operator_type::REDUCE_BY_KEY && idx == HCT::num_holders ? (idx = Is) : 0), ...);
        return idx;
    }(std::make_index_sequence<HCT::num_holders>{});
}
/// Eligibility: last holder CLOSE, exactly one REDUCE_BY_KEY, every other middle holder TRANSFORM/FILTER.
template<typename HCT>
constexpr bool chain_is_rbk_close() {
    if constexpr (HCT::num_holders < 2) {
        return false;
    } else if constexpr (HCT::template holder_at<HCT::num_holders - 1>::operation != operator_type::CLOSE) {
        return false;
    } else {
        return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
            constexpr size_t n_rbk = ((HCT::template holder_at<Is>::operation == operator_type::REDUCE_BY_KEY ? 1 : 0) + ... + 0);
            return n_rbk == 1 &&
                   ((HCT::template holder_at<Is>::operation == operator_type::REDUCE_BY_KEY ||
                     is_typed_kernel_middle_op(HCT::template holder_at<Is>::operation)) && ...);
        }(std::make_index_sequence<HCT::num_holders - 1>{});
    }
}

/// Upstream result of holders [0, S): (key, value).
template<typename HCT, size_t S, typename LCtx, typename ArgsT>
struct RbkKV {
    using R = typename UpstreamResult<S, HCT, LCtx, ArgsT>::type;
    using key_type = typename upstream_elem<R, 0>::type;
    using in_value_type = typename upstream_elem<R, 1>::type;
    static_assert(sizeof(key_type) == 4 && std::is_trivially_copyable_v<key_type>,
                  ".reduce_by_key(): keys must be 32-bit (unsigned int, int or float)");
};
template<typename K> __device__ __forceinline__ uint32_t rbk_key_bits(const K& k) { uint32_t u; memcpy(&u, &k, 4); return u; }
template<typename K> __device__ __forceinline__ K rbk_key_from(uint32_t u) { K k; memcpy(&k, &u, 4); return k; }
__device__ __forceinline__ uint32_t rbk_hash(uint32_t k) {
    k ^= k >> 16; k *= 0x7feb352du; k ^= k >> 15; k *= 0x846ca68bu; k ^= k >> 16; return k;
}

// -DANDES_RBK_DIAG: [first block start, last block end] globaltimer spans of the
// reduce_by_key kernels (k: 0 produce, 1 clear, 2 insert, 3 compact) + M and cap.
#ifdef ANDES_RBK_DIAG
static __device__ unsigned long long andes_rbk_diag[10];
#define ANDES_RBK_DIAG_BEGIN(k) do { if (threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); atomicMin(&andes_rbk_diag[2 * (k)], _t); } } while (0)
#define ANDES_RBK_DIAG_END(k) do { if (threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); atomicMax(&andes_rbk_diag[2 * (k) + 1], _t); } } while (0)
#else
#define ANDES_RBK_DIAG_BEGIN(k) ((void)0)
#define ANDES_RBK_DIAG_END(k) ((void)0)
#endif

struct RbkScratchHeader {
    unsigned int m;                 // partial pairs written by the produce blocks
    unsigned int exit_ctr[4];       // produce, clear, insert, compact
    unsigned int out_ctr;           // dense output index dispenser
    uint32_t n;                     // logical tasks
    uint32_t cap;                   // global table slots (power of two), set by the last produce block
    uint32_t cached;
    uint32_t special_used;          // key bits 0xffffffff (the empty sentinel) live in a side slot
    uint32_t table_private;         // 1 = the table is a private allocation (the shared one was busy)
    uint32_t overflow;              // an insert found the table full (distinct keys > estimate): redo at 2M
    uint32_t gen;                   // table generation: the compact of a superseded (overflowed) table exits
    uint32_t redo_user_smem;        // overflow redo (rbk_redo_kernel): launch state stashed by the produce kernel
    void* redo_executor;
    void* redo_close_dest;
    unsigned int hll[256];          // HyperLogLog registers of the keys (distinct-count estimate)
};
static __device__ ScanScratchCache andes_rbk_cache = {nullptr, 0ull, 0u, 0u};       // header + pair buffers
static __device__ ScanScratchCache andes_rbk_table_cache = {nullptr, 0ull, 0u, 0u}; // global table
template<typename V>
struct RbkBufs { uint32_t* pk; V* pv; uint32_t* tk; V* tv; V* special; };
template<typename V>
__host__ __device__ inline uint64_t rbk_scratch_bytes(uint64_t n) {
    return scan_align16(sizeof(RbkScratchHeader)) + scan_align16(sizeof(V)) + scan_align16(n * 4) + scan_align16(n * sizeof(V));
}
template<typename V>
__host__ __device__ inline uint64_t rbk_table_bytes(uint64_t cap) { return scan_align16(cap * 4) + scan_align16(cap * sizeof(V)); }
template<typename V>
__device__ inline RbkBufs<V> rbk_bufs(RbkScratchHeader* h, void* table) {
    char* p = reinterpret_cast<char*>(h) + scan_align16(sizeof(RbkScratchHeader));
    RbkBufs<V> b;
    b.special = reinterpret_cast<V*>(p); p += scan_align16(sizeof(V));
    b.pk = reinterpret_cast<uint32_t*>(p); p += scan_align16((uint64_t)h->n * 4);
    b.pv = reinterpret_cast<V*>(p);
    char* q = static_cast<char*>(table);
    b.tk = reinterpret_cast<uint32_t*>(q); q += scan_align16((uint64_t)h->cap * 4);
    b.tv = reinterpret_cast<V*>(q);
    return b;
}
__device__ inline void rbk_release(RbkScratchHeader* scr, void* table) {
    if (scr->table_private) andes::global_free(table);
    else atomicExch(&andes_rbk_table_cache.busy, 0u);
    if (scr->cached) atomicExch(&andes_rbk_cache.busy, 0u);
    else andes::global_free(scr);
}

/// Insert (k, v) into a linear-probing table of `mask+1` slots with the reducer's commit.
/// Returns false only for a bounded table that ran out of probes (`max_probes`).
template<typename Red, typename V>
__device__ __forceinline__ bool rbk_insert(uint32_t* keys, V* vals, uint32_t mask, uint32_t k, V v, uint32_t max_probes,
                                           unsigned int* new_keys = nullptr) {
    uint32_t h = rbk_hash(k) & mask;
    for (uint32_t probe = 0; probe < max_probes; ++probe) {
        const uint32_t cur = keys[h];
        if (cur == k) { Red::commit(&vals[h], v); return true; }
        if (cur == rbk_empty) {
            const uint32_t prev = atomicCAS(&keys[h], rbk_empty, k);
            if (prev == rbk_empty && new_keys) atomicAdd(new_keys, 1u);
            if (prev == rbk_empty || prev == k) { Red::commit(&vals[h], v); return true; }
        }
        h = (h + 1) & mask;
    }
    return false;
}

template<typename KArgs, typename ExecutorType> __global__ void typed_rbk_compact_kernel(KArgs, ExecutorType*, RbkScratchHeader*, void*, void*, uint32_t, uint32_t);

// ── High-cardinality path (ANDES_RBK_SORT): when pre-aggregation leaves M partial pairs
// (M ~ n: almost every key distinct), a hash table sized 2M misses cache on every
// insert. Instead sort the M pairs by key (the .sort() passes, the pair index as the
// 4-byte payload) and reduce each run of equal keys:
//   seed (keys + index -> sort buffers, digit histograms; last block: offsets)
//   -> 4 radix passes -> segreduce (run heads -> Red::combine over the run -> downstream).
template<typename V>
__device__ inline void rbk_pair_bufs(RbkScratchHeader* h, uint32_t*& pk, V*& pv) {
    char* p = reinterpret_cast<char*>(h) + scan_align16(sizeof(RbkScratchHeader)) + scan_align16(sizeof(V));
    pk = reinterpret_cast<uint32_t*>(p); p += scan_align16((uint64_t)h->n * 4);
    pv = reinterpret_cast<V*>(p);
}
__device__ inline void rbk_release_scratch_only(RbkScratchHeader* scr) {
    if (scr->cached) atomicExch(&andes_rbk_cache.busy, 0u);
    else andes::global_free(scr);
}
template<typename KArgs, typename ExecutorType>
__global__ void typed_rbk_segreduce_kernel(KArgs kargs, ExecutorType* executor, RbkScratchHeader* scr, SortScratchHeader* sscr,
                                           void* close_dest, uint32_t user_smem);

template<typename KArgs, typename ExecutorType, typename V>
__global__ void rbk_sort_seed_kernel(KArgs kargs, ExecutorType* executor, RbkScratchHeader* rscr, SortScratchHeader* sscr,
                                     void* close_dest, uint32_t user_smem) {
    ANDES_KOCC(15);
    ANDES_RBK_DIAG_BEGIN(1);
    __shared__ uint32_t s_hist[4 * sort_radix];
    __shared__ uint32_t s_wsum[sort_nw];
    __shared__ unsigned int s_last;
    const uint32_t t = threadIdx.x, lane = t & 31u, w = t >> 5;
    uint32_t* pk; V* pv; rbk_pair_bufs<V>(rscr, pk, pv); (void)pv;
    const SortBufs b = sort_bufs(sscr);
    const uint32_t m = rscr->m;
    if (sscr->zero_status) {
        const uint64_t words = sort_status_words(m);
        for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + t; i < words; i += (uint64_t)gridDim.x * blockDim.x) b.status[i] = 0ull;
    }
    for (uint32_t i = t; i < 4 * sort_radix; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (uint32_t i = blockIdx.x * blockDim.x + t; i < m; i += gridDim.x * blockDim.x) {
        const uint32_t k = pk[i];
        b.keys[0][i] = k; b.vals[0][i] = i;
#pragma unroll
        for (uint32_t p = 0; p < 4; ++p) atomicAdd(&s_hist[p * sort_radix + ((k >> (8u * p)) & 255u)], 1u);
    }
    __syncthreads();
    for (uint32_t i = t; i < 4 * sort_radix; i += blockDim.x) if (s_hist[i]) atomicAdd(&b.ghist[i], s_hist[i]);
    __threadfence();
    __syncthreads();
    ANDES_RBK_DIAG_END(1);
    if (t == 0) s_last = (atomicAdd(&sscr->exit_ctr[0], 1u) == gridDim.x - 1) ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (uint32_t p = 0; p < 4; ++p) {                         // exclusive digit offsets per pass
        const uint32_t v = __ldcg(&b.ghist[p * sort_radix + t]);
        uint32_t x = v;
#pragma unroll
        for (uint32_t o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) s_wsum[w] = x;
        __syncthreads();
        uint32_t pre = 0;
#pragma unroll
        for (uint32_t ww = 0; ww < sort_nw; ++ww) if (ww < w) pre += s_wsum[ww];
        b.goff[p * sort_radix + t] = pre + x - v;
        __syncthreads();
    }
    if (t == 0) {
        sscr->n_alive = m;
        __threadfence();
        const uint32_t tiles = (m + sort_tile - 1) / sort_tile;
        sort_pass_kernel<ExecutorType, 0, false, true><<<tiles, sort_bt, 0, cudaStreamTailLaunch>>>(sscr);
        sort_pass_kernel<ExecutorType, 1, false, true><<<tiles, sort_bt, 0, cudaStreamTailLaunch>>>(sscr);
        sort_pass_kernel<ExecutorType, 2, false, true><<<tiles, sort_bt, 0, cudaStreamTailLaunch>>>(sscr);
        sort_pass_kernel<ExecutorType, 3, false, true><<<tiles, sort_bt, 0, cudaStreamTailLaunch>>>(sscr);
        const uint32_t nsm = executor->num_sms;
        const uint32_t want = (m + rbk_bt * 16u - 1) / (rbk_bt * 16u);
        const uint32_t sblocks = want < nsm * 8u ? (want ? want : 1u) : nsm * 8u;
        typed_rbk_segreduce_kernel<KArgs, ExecutorType><<<sblocks, rbk_bt, user_smem, cudaStreamTailLaunch>>>(
            kargs, executor, rscr, sscr, close_dest, user_smem);
    }
}

/// Runs of equal keys in the sorted pairs -> one (key, reduced value) each -> downstream.
/// A run starts at i == 0 or where the key changes; its head thread folds the run with
/// Red::combine (runs are short: pre-aggregation already merged repeats within a block).
template<typename KArgs, typename ExecutorType>
__global__ void typed_rbk_segreduce_kernel(KArgs kargs, ExecutorType* executor, RbkScratchHeader* scr, SortScratchHeader* sscr,
                                           void* close_dest, uint32_t user_smem) {
    ANDES_KOCC(14);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = rbk_holder_index<HCT>();
    constexpr size_t run_count = HCT::num_holders - 1;
    using Red = typename HCT::template holder_at<S>::lambda_type;
    using V = typename Red::value_type;
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using args_t = std::decay_t<decltype(kargs.args)>;
    using KV = RbkKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, args_t>;
    using K = typename KV::key_type;
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    __shared__ unsigned int s_win, s_last;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    uint32_t* pk; V* pv; rbk_pair_bufs<V>(scr, pk, pv); (void)pk;
    const SortBufs b = sort_bufs(sscr);
    const uint32_t* sk = b.keys[0];
    const uint32_t* si = b.vals[0];
    const uint32_t m = scr->m, lane = threadIdx.x & 31u;
    if (threadIdx.x == 0) s_win = 0xffffffffu;
    ANDES_RBK_DIAG_BEGIN(3);
    __syncthreads();
    bool have_first = false; uint32_t first_idx = 0xffffffffu; close_output first_result{};
    auto downstream = [&](uint32_t idx, uint32_t kb, V v) {
        LCtx ctx{allocator, executor, idx, 0};
        set_fanout_sizes(ctx, kargs);
        bool alive = true;
        auto post_args = make_arg_pack(rbk_key_from<K>(kb), v);
        auto result = run_holder_chain_filtered<S + 1, run_count>(kargs.holder_chain, ctx, post_args, alive);
        if (alive && !have_first) {
            have_first = true; first_idx = idx;
            using Rr = std::decay_t<decltype(result)>;
            if constexpr (is_arg_pack_v<Rr>) first_result = result;
            else first_result = tuple_to_argpack(result);
        }
    };
    constexpr uint32_t CPT = 16, CHUNK = rbk_bt * CPT;
    __shared__ uint32_t s_wsum[rbk_bt / 32];
    __shared__ unsigned int s_cbase;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t cbase = blockIdx.x * CHUNK; cbase < m; cbase += gridDim.x * CHUNK) {
        uint32_t head = 0, cnt = 0;
#pragma unroll
        for (uint32_t k = 0; k < CPT; ++k) {
            const uint32_t i = cbase + k * rbk_bt + threadIdx.x;
            if (i < m && (i == 0 || sk[i - 1] != sk[i])) { head |= 1u << k; ++cnt; }
        }
        uint32_t x = cnt;
#pragma unroll
        for (uint32_t o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) s_wsum[warp] = x;
        __syncthreads();
        uint32_t pre = 0, total = 0;
#pragma unroll
        for (uint32_t ww = 0; ww < rbk_bt / 32; ++ww) { if (ww < warp) pre += s_wsum[ww]; total += s_wsum[ww]; }
        if (threadIdx.x == 0) s_cbase = total ? atomicAdd(&scr->out_ctr, total) : 0u;
        __syncthreads();
        uint32_t idx = s_cbase + pre + x - cnt;
#pragma unroll 1
        for (uint32_t k = 0; k < CPT; ++k) {
            if ((head >> k) & 1u) {
                const uint32_t i = cbase + k * rbk_bt + threadIdx.x;
                const uint32_t kb = sk[i];
                V v = pv[si[i]];
                for (uint32_t j = i + 1; j < m && sk[j] == kb; ++j) v = Red::combine(v, pv[si[j]]);
                downstream(idx++, kb, v);
            }
        }
        __syncthreads();                                              // s_wsum / s_cbase reuse
    }
    sort_close_forward(kargs, close_dest, have_first, first_idx, first_result, &s_win);
    __syncthreads();
    ANDES_RBK_DIAG_END(3);
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = (atomicAdd(&scr->exit_ctr[3], 1u) == gridDim.x - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last && threadIdx.x == 0) { sort_release_scratch(sscr); rbk_release_scratch_only(scr); }
}

template<typename Red, typename V>
__global__ void rbk_clear_kernel(RbkScratchHeader* scr, void* table) {
    ANDES_KOCC(5);
    ANDES_RBK_DIAG_BEGIN(1);
    const RbkBufs<V> b = rbk_bufs<V>(scr, table);
    const uint32_t cap = scr->cap;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += gridDim.x * blockDim.x) { b.tk[i] = rbk_empty; b.tv[i] = Red::default_value(); }
    if (blockIdx.x == 0 && threadIdx.x == 0) *b.special = Red::default_value();
    __syncthreads(); ANDES_RBK_DIAG_END(1);
}
template<typename KArgs, typename V>
__device__ inline KArgs* rbk_kargs_stash(RbkScratchHeader* h) {
    return reinterpret_cast<KArgs*>(reinterpret_cast<char*>(h) + rbk_scratch_bytes<V>(h->n));
}
template<typename KArgs, typename ExecutorType, typename Red, typename V> __global__ void rbk_redo_kernel(RbkScratchHeader*, void*);

/// Insert the M pairs into the global table. The table is sized from the distinct-key
/// estimate; probing is bounded (generation 0) so an undersized table is detected fast
/// (overflow) and rbk_redo_kernel rebuilds it at 2M slots. Launch-free on the normal
/// path: the redo kernel takes only pointers (kargs are stashed in the scratch).
template<typename KArgs, typename ExecutorType, typename Red, typename V>
__global__ void rbk_insert_kernel(RbkScratchHeader* scr, void* table) {
    ANDES_KOCC(6);
    ANDES_RBK_DIAG_BEGIN(2);
    const RbkBufs<V> b = rbk_bufs<V>(scr, table);
    const uint32_t m = scr->m, mask = scr->cap - 1;
    const uint32_t max_probes = scr->gen ? mask + 1u : (mask + 1u < 256u ? mask + 1u : 256u);
    uint32_t iter = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x, ++iter) {
        // being redone anyway: poll the flag only now and then (a per-element poll
        // serializes this latency-bound loop on an L2 round trip)
        if ((iter & 31u) == 31u && *reinterpret_cast<volatile uint32_t*>(&scr->overflow)) break;
        const uint32_t k = b.pk[i];
        if (k == rbk_empty) { Red::commit(b.special, b.pv[i]); scr->special_used = 1u; }
        else if (!rbk_insert<Red>(b.tk, b.tv, mask, k, b.pv[i], max_probes)) { scr->overflow = 1u; break; }
    }
    __syncthreads(); ANDES_RBK_DIAG_END(2);
    if (threadIdx.x != 0) return;
    __threadfence();
    if (atomicAdd(&scr->exit_ctr[2], 1u) != gridDim.x - 1) return;
    __threadfence();
    if (*reinterpret_cast<volatile uint32_t*>(&scr->overflow))
        rbk_redo_kernel<KArgs, ExecutorType, Red, V><<<1, 1, 0, cudaStreamTailLaunch>>>(scr, table);
}

/// Overflow: retire the table, rebuild at 2M slots (unbounded probes) under a new
/// generation; the compact queued for the old table sees the stale generation and exits.
template<typename KArgs, typename ExecutorType, typename Red, typename V>
__global__ void rbk_redo_kernel(RbkScratchHeader* scr, void* table) {
    if (scr->table_private) andes::global_free(table);
    else atomicExch(&andes_rbk_table_cache.busy, 0u);
    const uint32_t m = scr->m;
    uint32_t cap = 1024; while (cap < 2u * m && cap < 0x80000000u) cap <<= 1;
    void* t2 = andes::global_malloc(rbk_table_bytes<V>(cap));
    andes_assert(t2 != nullptr, ".reduce_by_key(): table allocation failed\n");
    scr->cap = cap; scr->table_private = 1u; scr->overflow = 0u; scr->out_ctr = 0u; scr->special_used = 0u;
    scr->exit_ctr[2] = 0u; scr->exit_ctr[3] = 0u;
    const uint32_t gen = ++scr->gen;
    __threadfence();
    auto* executor = static_cast<ExecutorType*>(scr->redo_executor);
    const KArgs kargs = *rbk_kargs_stash<KArgs, V>(scr);
    const uint32_t nsm = executor->num_sms;
    const uint32_t cblocks = (cap + rbk_bt - 1) / rbk_bt < nsm * 8u ? (cap + rbk_bt - 1) / rbk_bt : nsm * 8u;
    const uint32_t iblocks = m == 0 ? 1u : ((m + rbk_bt - 1) / rbk_bt < nsm * 16u ? (m + rbk_bt - 1) / rbk_bt : nsm * 16u);
    rbk_clear_kernel<Red, V><<<cblocks, rbk_bt, 0, cudaStreamTailLaunch>>>(scr, t2);
    rbk_insert_kernel<KArgs, ExecutorType, Red, V><<<iblocks, rbk_bt, 0, cudaStreamTailLaunch>>>(scr, t2);
    typed_rbk_compact_kernel<KArgs, ExecutorType><<<cblocks, rbk_bt, scr->redo_user_smem, cudaStreamTailLaunch>>>(
        kargs, executor, scr, t2, scr->redo_close_dest, scr->redo_user_smem, gen);
}

/// Produce: upstream holders + shared-memory pre-aggregation. Blocks are persistent
/// (~ANDES_RBK_BLOCKS_PER_SM per SM) and stream many tiles through one smem table, so a
/// repeated key collapses across all of a block's tiles; the table is flushed (appended
/// to the pair buffer) only when half full, plus once at the end. Keys that miss the
/// bounded probe spill per tile. The sentinel key bits get their own smem accumulator.
template<typename KArgs, typename ExecutorType>
__global__ void typed_rbk_produce_kernel(KArgs kargs, ExecutorType* executor, uint64_t n, RbkScratchHeader* scr,
                                         void* close_dest, uint32_t user_smem) {
    ANDES_KOCC(4);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = rbk_holder_index<HCT>();
    using Red = typename HCT::template holder_at<S>::lambda_type;
    using V = typename Red::value_type;
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using args_t = std::decay_t<decltype(kargs.args)>;
    using KV = RbkKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, args_t>;
    constexpr uint32_t rbk_tile = rbk_tile_for<V>(), rbk_slots = rbk_slots_for<V>(), IPT = rbk_tile / rbk_bt;
    static_assert(rbk_tile >= rbk_slots, "the staging buffer must hold a full table flush");
    __shared__ uint32_t s_key[rbk_slots];
    __shared__ V s_val[rbk_slots];
    __shared__ uint32_t s_out_key[rbk_tile];            // per-tile spills, and the table-flush staging
    __shared__ V s_out_val[rbk_tile];
    __shared__ V s_special;
    __shared__ unsigned int s_nspill, s_nkeys, s_nout, s_base, s_last, s_special_used;
    __shared__ unsigned int s_hll[256];                 // HyperLogLog registers of this block's keys
    __shared__ unsigned int s_pass, s_newk;             // pass-through mode / new keys seen before the last flush
    __shared__ float s_hsum[rbk_bt / 32];
    __shared__ unsigned int s_hzero[rbk_bt / 32];
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    auto local_args = kargs.args;
    const uint32_t t = threadIdx.x;
    ANDES_RBK_DIAG_BEGIN(0);
    for (uint32_t i = t; i < rbk_slots; i += rbk_bt) { s_key[i] = rbk_empty; s_val[i] = Red::default_value(); }
    for (uint32_t i = t; i < 256; i += rbk_bt) s_hll[i] = 0;
    if (t == 0) { s_nspill = 0; s_nkeys = 0; s_nout = 0; s_special_used = 0; s_special = Red::default_value(); s_pass = 0; s_newk = 0; }
    __syncthreads();
    const RbkBufs<V> b = rbk_bufs<V>(scr, nullptr);
    // block-uniform: append s_out[0, cnt) to one reserved span of the pair buffer
    auto flush_out = [&](unsigned cnt) {
        if (t == 0) s_base = cnt ? atomicAdd(&scr->m, cnt) : 0u;
        __syncthreads();
        for (uint32_t i = t; i < cnt; i += rbk_bt) { b.pk[s_base + i] = s_out_key[i]; b.pv[s_base + i] = s_out_val[i]; }
        __syncthreads();
    };
    // block-uniform: move the occupied table slots to the staging buffer, append them, reset the table
    auto flush_table = [&]() {
        if (t == 0) s_nout = 0;
        __syncthreads();
        for (uint32_t i = t; i < rbk_slots; i += rbk_bt) {
            if (s_key[i] != rbk_empty) {
                const unsigned at = atomicAdd(&s_nout, 1u);
                s_out_key[at] = s_key[i]; s_out_val[at] = s_val[i];
                s_key[i] = rbk_empty; s_val[i] = Red::default_value();
            }
        }
        __syncthreads();
        const unsigned cnt = s_nout;
        if (t == 0) { s_newk += s_nkeys; s_nkeys = 0; }
        flush_out(cnt);
    };
    const uint64_t n_tiles = (n + rbk_tile - 1) / rbk_tile;
    for (uint64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const uint64_t base = tile * rbk_tile;
        // Every producer of the tile first (keys / values in registers), then the
        // shared-memory inserts: an insert between two producers would order the next
        // producer's (possibly aliasing) user load behind it (same fix as .scan()).
        uint32_t kbs[IPT]; V vs[IPT]; uint32_t live = 0;
#pragma unroll
        for (uint32_t j = 0; j < IPT; ++j) {
            const uint64_t lt = base + (uint64_t)j * rbk_bt + t;      // striped: coalesced user access
            kbs[j] = 0; vs[j] = V{};
            if (lt >= n) continue;
            LCtx ctx{allocator, executor, lt, 0};
            set_fanout_sizes(ctx, kargs);
            bool alive = true;
            if constexpr (S == 0) {
                kbs[j] = rbk_key_bits(local_args.template get<0>()); vs[j] = (V)local_args.template get<1>();
            } else {
                auto r = run_holder_chain_filtered<0, S>(kargs.holder_chain, ctx, local_args, alive);
                if (alive) { kbs[j] = rbk_key_bits(r.template get<0>()); vs[j] = (V)r.template get<1>(); }
            }
            if (alive) live |= 1u << j;
        }
#pragma unroll 1
        for (uint32_t j = 0; j < IPT; ++j) {
            if (!((live >> j) & 1u)) continue;
            const uint32_t kb = kbs[j]; const V v = vs[j];
            {   // distinct-count sketch: register = top 8 hash bits, rank = leading zeros of the rest + 1
                const uint32_t h = rbk_hash(kb);
                atomicMax(&s_hll[h >> 24], (uint32_t)__clz((h << 8) | 0x80u) + 1u);
            }
            if (kb == rbk_empty) { Red::commit(&s_special, v); s_special_used = 1u; }      // sentinel bits
            else if (s_pass || !rbk_insert<Red>(s_key, s_val, rbk_slots - 1, kb, v, 8u, &s_nkeys)) {
                const unsigned at = atomicAdd(&s_nspill, 1u);                            // < rbk_tile
                s_out_key[at] = kb; s_out_val[at] = v;
            }
        }
        __syncthreads();
        const unsigned ns = s_nspill;
        if (ns) { flush_out(ns); if (t == 0) s_nspill = 0; __syncthreads(); }
        if (!s_pass && s_nkeys > rbk_slots / 2) flush_table();
#if ANDES_RBK_PASS_THROUGH
        // Pre-aggregation that mostly meets new keys (> 3/4 of this block's first 4
        // tiles) only adds probes and flush scans: from here every pair goes straight to
        // the pair buffer. Hot keys (skew) or few distinct keys keep the table.
        if (!s_pass && tile == blockIdx.x + 3ull * gridDim.x && 4ull * (s_newk + s_nkeys) > 3ull * 4ull * rbk_tile) {
            flush_table();
            if (t == 0) s_pass = 1u;
            __syncthreads();
        }
#endif
    }
    flush_table();
    if (s_special_used) {                                                  // block-uniform (smem flag)
        if (t == 0) { s_out_key[0] = rbk_empty; s_out_val[0] = s_special; }
        __syncthreads();
        flush_out(1u);
    }
    for (uint32_t i = t; i < 256; i += rbk_bt) if (s_hll[i]) atomicMax(&scr->hll[i], s_hll[i]);
    __threadfence();
    __syncthreads();
    ANDES_RBK_DIAG_END(0);
    if (t == 0) s_last = (atomicAdd(&scr->exit_ctr[0], 1u) == gridDim.x - 1) ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    // Last block: HyperLogLog estimate of the distinct keys (256 registers, one per thread).
    __threadfence();
    float hsum; unsigned hzero;
    {
        const unsigned r = t < 256u ? __ldcg(&scr->hll[t]) : 0u;
        float x = t < 256u ? __uint_as_float((127u - r) << 23) : 0.f;   // 2^-r
        unsigned z = (t < 256u && r == 0u) ? 1u : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { x += __shfl_xor_sync(0xffffffffu, x, o); z += __shfl_xor_sync(0xffffffffu, z, o); }
        if ((t & 31u) == 0) { s_hsum[t >> 5] = x; s_hzero[t >> 5] = z; }
        __syncthreads();
        hsum = 0.f; hzero = 0u;
        for (uint32_t ww = 0; ww < rbk_bt / 32; ++ww) { hsum += s_hsum[ww]; hzero += s_hzero[ww]; }
    }
    if (t != 0) return;
    float d_est = 0.7182f * 256.f * 256.f / hsum;
    if (d_est <= 640.f && hzero != 0u) d_est = 256.f * logf(256.f / (float)hzero);   // small-range correction
#ifdef ANDES_RBK_DEBUG_LOW_ESTIMATE
    d_est *= (1.f / 64.f);                                    // debug: force the overflow fallback
#endif
    // Last block: size the global table from M, claim it, launch clear -> insert -> compact.
    __threadfence();
    const uint32_t m = atomicAdd(&scr->m, 0u);
#if ANDES_RBK_SORT
    if (m >= ANDES_RBK_SORT_MIN_DISTINCT && d_est >= (float)ANDES_RBK_SORT_MIN_DISTINCT) {   // high cardinality: sort the pairs
        SortScratchHeader* sscr = sort_scratch_acquire(m, true);
#ifdef ANDES_RBK_DIAG
        andes_rbk_diag[8] = m; andes_rbk_diag[9] = 0;                  // cap 0 = sort path
#endif
        const uint32_t nsm = executor->num_sms;
        const uint32_t want = (m + rbk_bt * 8u - 1) / (rbk_bt * 8u);
        const uint32_t sblocks = want < nsm * 8u ? want : nsm * 8u;
        rbk_sort_seed_kernel<KArgs, ExecutorType, V><<<sblocks, sort_bt, 0, cudaStreamTailLaunch>>>(
            kargs, executor, scr, sscr, close_dest, user_smem);
        return;
    }
#endif
    // Size the table from the distinct estimate (2.5x headroom), not from M: with many
    // repeats left after pre-aggregation (M ~ n, few distinct keys) a 2M-slot table
    // misses cache on every insert. A low estimate is caught by the insert kernel
    // (overflow) and redone at 2M slots by the compact kernel.
    const uint64_t want_slots = (uint64_t)fminf(2.5f * d_est, 4294967295.f);
    const uint64_t bound = 2ull * m;
    const uint64_t target = want_slots < bound ? want_slots : bound;
    uint32_t cap = 1024; while (cap < target && cap < 0x80000000u) cap <<= 1;
    const uint64_t tbytes = rbk_table_bytes<V>(cap);
    void* table = nullptr;
    scr->table_private = 1u;
    if (atomicCAS(&andes_rbk_table_cache.busy, 0u, 1u) == 0u) {          // own the cached table
        __threadfence();
        if (andes_rbk_table_cache.bytes < tbytes) {                       // grow (rare)
            if (andes_rbk_table_cache.ptr) andes::global_free(andes_rbk_table_cache.ptr);
            const unsigned long long cbytes = tbytes + tbytes / 4;
            andes_rbk_table_cache.ptr = andes::global_malloc(cbytes);
            andes_rbk_table_cache.bytes = andes_rbk_table_cache.ptr ? cbytes : 0ull;
        }
        if (andes_rbk_table_cache.ptr) { table = andes_rbk_table_cache.ptr; scr->table_private = 0u; }
        else atomicExch(&andes_rbk_table_cache.busy, 0u);
    }
    if (!table) table = andes::global_malloc(tbytes);                    // concurrent reduce_by_key: private table
    andes_assert(table != nullptr, ".reduce_by_key(): table allocation failed (", tbytes, " bytes)\n");
    scr->cap = cap;
#ifdef ANDES_RBK_DIAG
    andes_rbk_diag[8] = m; andes_rbk_diag[9] = cap;
#endif
    __threadfence();
    const uint32_t nsm = executor->num_sms;
    const uint32_t cblocks = (cap + rbk_bt - 1) / rbk_bt < nsm * 8u ? (cap + rbk_bt - 1) / rbk_bt : nsm * 8u;
    const uint32_t iblocks = m == 0 ? 1u : ((m + rbk_bt - 1) / rbk_bt < nsm * 16u ? (m + rbk_bt - 1) / rbk_bt : nsm * 16u);
    rbk_clear_kernel<Red, V><<<cblocks, rbk_bt, 0, cudaStreamTailLaunch>>>(scr, table);
    // stash the launch state for a possible overflow redo (rbk_redo_kernel)
    memcpy((void*)rbk_kargs_stash<KArgs, V>(scr), (const void*)&kargs, sizeof(KArgs));
    scr->redo_executor = executor; scr->redo_close_dest = close_dest; scr->redo_user_smem = user_smem;
    __threadfence();
    rbk_insert_kernel<KArgs, ExecutorType, Red, V><<<iblocks, rbk_bt, 0, cudaStreamTailLaunch>>>(scr, table);
    typed_rbk_compact_kernel<KArgs, ExecutorType><<<cblocks, rbk_bt, user_smem, cudaStreamTailLaunch>>>(
        kargs, executor, scr, table, close_dest, user_smem, 0u);
}

/// Compact the occupied slots and run the downstream holders on (key, reduced_value).
/// The last block releases the scratch and the table.
template<typename KArgs, typename ExecutorType>
__global__ void typed_rbk_compact_kernel(KArgs kargs, ExecutorType* executor, RbkScratchHeader* scr, void* table,
                                         void* close_dest, uint32_t user_smem, uint32_t gen) {
    ANDES_KOCC(7);
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t S = rbk_holder_index<HCT>();
    constexpr size_t run_count = HCT::num_holders - 1;
    using Red = typename HCT::template holder_at<S>::lambda_type;
    using V = typename Red::value_type;
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using args_t = std::decay_t<decltype(kargs.args)>;
    using KV = RbkKV<std::decay_t<decltype(kargs.holder_chain)>, S, LCtx, args_t>;
    using K = typename KV::key_type;
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    __shared__ unsigned int s_win, s_last;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    if (gen != *reinterpret_cast<volatile uint32_t*>(&scr->gen)) return;   // this table overflowed: superseded
    const RbkBufs<V> b = rbk_bufs<V>(scr, table);
    const uint32_t cap = scr->cap, lane = threadIdx.x & 31u;
    if (threadIdx.x == 0) s_win = 0xffffffffu;
    ANDES_RBK_DIAG_BEGIN(3);
    __syncthreads();
    bool have_first = false; uint32_t first_idx = 0xffffffffu; close_output first_result{};
    auto downstream = [&](uint32_t idx, uint32_t kb, V v) {
        LCtx ctx{allocator, executor, idx, 0};
        set_fanout_sizes(ctx, kargs);
        bool alive = true;
        auto post_args = make_arg_pack(rbk_key_from<K>(kb), v);
        auto result = run_holder_chain_filtered<S + 1, run_count>(kargs.holder_chain, ctx, post_args, alive);
        if (alive && !have_first) {
            have_first = true; first_idx = idx;
            using Rr = std::decay_t<decltype(result)>;
            if constexpr (is_arg_pack_v<Rr>) first_result = result;
            else first_result = tuple_to_argpack(result);
        }
    };
    // One output-index atomic per chunk of RBK_CHUNK slots: each thread counts its
    // RBK_CPT slots, a block scan places them, thread 0 reserves the chunk's span.
    constexpr uint32_t RBK_CPT = 16, RBK_CHUNK = rbk_bt * RBK_CPT;
    __shared__ uint32_t s_wsum[rbk_bt / 32];
    __shared__ unsigned int s_cbase;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t cbase = blockIdx.x * RBK_CHUNK; cbase < cap; cbase += gridDim.x * RBK_CHUNK) {
        uint32_t occ = 0, cnt = 0;
#pragma unroll
        for (uint32_t k = 0; k < RBK_CPT; ++k) {
            const uint32_t i = cbase + k * rbk_bt + threadIdx.x;
            if (i < cap && b.tk[i] != rbk_empty) { occ |= 1u << k; ++cnt; }
        }
        uint32_t x = cnt;
#pragma unroll
        for (uint32_t o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) s_wsum[warp] = x;
        __syncthreads();
        uint32_t pre = 0, total = 0;
#pragma unroll
        for (uint32_t ww = 0; ww < rbk_bt / 32; ++ww) { if (ww < warp) pre += s_wsum[ww]; total += s_wsum[ww]; }
        if (threadIdx.x == 0) s_cbase = total ? atomicAdd(&scr->out_ctr, total) : 0u;
        __syncthreads();
        uint32_t idx = s_cbase + pre + x - cnt;
#pragma unroll
        for (uint32_t k = 0; k < RBK_CPT; ++k) {
            if ((occ >> k) & 1u) { const uint32_t i = cbase + k * rbk_bt + threadIdx.x; downstream(idx++, b.tk[i], b.tv[i]); }
        }
        __syncthreads();                                              // s_wsum / s_cbase reuse
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && scr->special_used)                 // key bits 0xffffffff
        downstream(atomicAdd(&scr->out_ctr, 1u), rbk_empty, *b.special);
    sort_close_forward(kargs, close_dest, have_first, first_idx, first_result, &s_win);
    __syncthreads();
    ANDES_RBK_DIAG_END(3);
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = (atomicAdd(&scr->exit_ctr[3], 1u) == gridDim.x - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last && threadIdx.x == 0) rbk_release(scr, table);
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
    // [T|F]* SCAN [T|F]* CLOSE group -> one typed_scan_kernel launch.
    static constexpr bool has_scan_close = chain_is_scan_close<HolderChainType>();
    // [T|F]* SORT [T|F]* CLOSE group -> produce kernel + 4 tail-launched radix passes
    // (one kernel when the input fits a tile).
    static constexpr bool has_sort_close = chain_is_sort_close<HolderChainType>();
    // [T|F]* REDUCE_BY_KEY [T|F]* CLOSE group -> produce + clear + insert + compact kernels.
    static constexpr bool has_rbk_close = chain_is_rbk_close<HolderChainType>();
    // [T|F]* SORT_CMP [T|F]* CLOSE group -> produce (block sort) + merge passes + final.
    static constexpr bool has_sortcmp_close = chain_is_sortcmp_close<HolderChainType>();
    static constexpr bool has_group_kernel = has_scan_close || has_sort_close || has_rbk_close || has_sortcmp_close;
    // .scan() / .sort() / .reduce_by_key() exist only as whole-group kernels over
    // the logical tasks of the enclosing for_each. A group that holds one of them
    // but is not in the [T|F]* OP [T|F]* CLOSE form (e.g. every holder split into
    // its own group by -DANDES_FUSION=0) has no implementation; it used to fail
    // deep in the generic path (tuple_to_argpack). Say so up front instead.
    static constexpr bool has_group_primitive = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        return ((HolderChainType::template holder_at<Is>::operation == operator_type::SCAN ||
                 HolderChainType::template holder_at<Is>::operation == operator_type::SORT ||
                 HolderChainType::template holder_at<Is>::operation == operator_type::SORT_CMP ||
                 HolderChainType::template holder_at<Is>::operation == operator_type::REDUCE_BY_KEY) || ...);
    }(std::make_index_sequence<HolderChainType::num_holders>{});
    static_assert(!has_group_primitive || has_group_kernel,
        ".scan() / .sort() / .top_k() / .sort_comparator() / .reduce_by_key() must form one fused group with the "
        "transforms / filters after it (block size 1). They are not available under -DANDES_FUSION=0.");
    // The next group is the flow's last and holds only CLOSE_PASSTHROUGH (it just
    // frees the close metadata), and no SUBFLOW / DEVICE_SUBFLOW is in the path.
    static constexpr bool next_is_terminal_passthrough = [] {
        using TP = std::remove_reference_t<TaskPathType>;
        if constexpr (TaskIndex + 2 != TP::task_count) {
            return false;
        } else {
            using FG = std::decay_t<decltype(std::declval<typename TP::fused_groups_type>().template get<TaskIndex + 1>())>;
            using HC = decltype(HolderChain(std::declval<FG>()));
            using lc_chain = typename ConvertTupleToHolderChain<typename TP::injected_chain_type>::type;
            constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                         lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
            }(std::make_index_sequence<lc_chain::num_holders>{});
            return !path_has_subflow && HC::num_holders == 1 &&
                   HC::template holder_at<0>::operation == operator_type::CLOSE_PASSTHROUGH;
        }
    }();
    // Runtime half of the tail elision: nothing downstream observes this flow's result.
    template<typename CloseOutput>
    __device__ bool can_elide_close_tail() const {
        if constexpr (ANDES_CLOSE_ELIDE_TAIL && next_is_terminal_passthrough &&
                      !argpack_has_device_future<CloseOutput>::value) {
            return this->future_ptr == nullptr && this->parent_reducer_ptr == nullptr &&
                   this->carry_ptr == nullptr;
        } else {
            return false;
        }
    }
    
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
        // (Ablation: ANDES_FAST_REDUCE gates the typed reduce kernel, ANDES_DEVIRT
        // the vtable-free typed CLOSE kernel — see task_base.cuh.)
        if constexpr (typed_launchable) {
            fast_reduce = true;
        }
    }

    /// Static trampoline that casts to concrete type and calls run() directly (no vtable)
    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id) {
        // Virtual call through the base (as before: run() is virtual). Naming
        // the concrete run() here would force its instantiation inside the
        // previous stage's, nesting every stage of a Flows chain (O(chain length)
        // template depth); through the base it is instantiated via the vtable.
        return base->run(allocator, round, tid, block_id);
    }

    // Eligibility for the typed_run_kernel CLOSE-ending fast path. Last
    // holder must be CLOSE; every middle holder must be TRANSFORM or
    // FILTER. The kernel uses CloseMetadata::try_finalize()'s atomicCAS to
    // claim a single winner across all alive threads — same mechanism as
    // the slow path's CLOSE handler — so first-surviving-task semantics
    // are preserved for FILTER + CLOSE chains.
    static constexpr bool has_close_ending = []() constexpr {
        if constexpr (HolderChainType::num_holders > 0) {
            if constexpr (HolderChainType::template holder_at<HolderChainType::num_holders - 1>::operation != operator_type::CLOSE)
                return false;
            else if constexpr (CloseMultiArrivalOf<TaskPathType, TaskIndex>::value)   // see CloseGroupMultiArrival
                return false;
            else
                return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((is_typed_kernel_middle_op(
                        HolderChainType::template holder_at<Is>::operation)) && ...);
                }(std::make_index_sequence<HolderChainType::num_holders - 1>{});
        }
        return false;
    }();
    // This group runs as a typed kernel launched by launch_custom_kernel (fast_reduce).
    static constexpr bool typed_launchable =
        (has_fast_reduce && ANDES_FAST_REDUCE) || (has_close_ending && ANDES_DEVIRT) || has_group_kernel;

    // ANDES_STAGE_CHAIN eligibility of this group's continuation (see andes_chain_slot).
    static constexpr bool chain_op_ok(operator_type op) {
        return op == operator_type::CLOSE_PASSTHROUGH || op == operator_type::BUILD_METADATA ||
               op == operator_type::TRANSFORM || op == operator_type::FILTER || op == operator_type::FOR_EACH;
    }
    static constexpr bool next_group_chainable = [] {
        using TP = std::remove_reference_t<TaskPathType>;
        if constexpr (!ANDES_STAGE_CHAIN || TaskIndex + 1 >= TP::task_count) {
            return false;
        } else {
            using NG = std::decay_t<decltype(std::declval<typename TP::fused_groups_type>().template get<TaskIndex + 1>())>;
            using NHC = decltype(HolderChain(std::declval<NG>()));
            constexpr bool ops_ok = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return (chain_op_ok(NHC::template holder_at<Is>::operation) && ...);
            }(std::make_index_sequence<NHC::num_holders>{});
            using lc_chain = typename ConvertTupleToHolderChain<typename TP::injected_chain_type>::type;
            constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                         lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
            }(std::make_index_sequence<lc_chain::num_holders>{});
            return ops_ok && NHC::template holder_at<0>::block_size == 1u && !path_has_subflow;
        }
    }();

    // ANDES_REDUCE_CHAIN: may a typed REDUCE stage tail-launch its result
    // continuation (EXTRACT_REDUCER_RESULT ...) instead of deferring it to the
    // holder queue? The holder drain runs only after the whole round, i.e. after
    // EVERY kernel that could commit into the reducer; a tail launch waits only for
    // this grid tree. So the reducer must have exactly one contributor launch, and
    // nothing may be waiting on it besides the flow's own future:
    //   * every op of the flow is one of BUILD_METADATA / FOR_EACH / TRANSFORM /
    //     FILTER / REDUCE / EXTRACT_REDUCER_RESULT / CLOSE_PASSTHROUGH (no subflow,
    //     device subflow, while, recurse, frontier, wave, deterministic reduce or
    //     aggregate -- none of those can feed or hold this reducer), and
    //   * the flow has exactly one FOR_EACH: the one-task seed group spawns one task,
    //     whose single typed launch is the reducer's only contributor;
    //   * the continuation group spawns nothing (no FOR_EACH) and runs at block 1,
    //     so its one-thread tail kernel needs no executor round.
    // Runtime half (launch_custom_kernel): no parent reducer / carry.
    static constexpr bool reduce_chain_path_op_ok(operator_type op) {
        return op == operator_type::BUILD_METADATA || op == operator_type::FOR_EACH ||
               op == operator_type::TRANSFORM || op == operator_type::FILTER ||
               op == operator_type::REDUCE || op == operator_type::EXTRACT_REDUCER_RESULT ||
               op == operator_type::CLOSE_PASSTHROUGH;
    }
    static constexpr bool reduce_tail_chainable = [] {
        using TP = std::remove_reference_t<TaskPathType>;
        if constexpr (!ANDES_REDUCE_CHAIN || TaskIndex + 1 >= TP::task_count) {
            return false;
        } else {
            using lc_chain = typename ConvertTupleToHolderChain<typename TP::injected_chain_type>::type;
            constexpr bool path_ok = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return (reduce_chain_path_op_ok(lc_chain::template holder_at<Is>::operation) && ...);
            }(std::make_index_sequence<lc_chain::num_holders>{});
            constexpr size_t n_for_each = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return ((lc_chain::template holder_at<Is>::operation == operator_type::FOR_EACH ? size_t(1) : size_t(0)) + ... + size_t(0));
            }(std::make_index_sequence<lc_chain::num_holders>{});
            using NG = std::decay_t<decltype(std::declval<typename TP::fused_groups_type>().template get<TaskIndex + 1>())>;
            using NHC = decltype(HolderChain(std::declval<NG>()));
            constexpr bool next_spawns = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return ((NHC::template holder_at<Is>::operation == operator_type::FOR_EACH) || ...);
            }(std::make_index_sequence<NHC::num_holders>{});
            return path_ok && n_for_each == 1 && !next_spawns && NHC::template holder_at<0>::block_size == 1u;
        }
    }();

    /// CDP: launch a typed kernel from device code
    __device__ void launch_custom_kernel(void* executor_ptr, uint32_t round, uint64_t n_logical_tasks, uint32_t n_blocks, uint32_t smem_bytes) override {
        if constexpr (has_valid_executor<TaskPathType>::value) {
        using executor_type = typename std::remove_reference_t<TaskPathType>::executor_type;
        auto* executor = static_cast<executor_type*>(executor_ptr);
        // For BS=1, no team sync needed — launch with ExecutorBlockSize for occupancy.
        // For BS>1, launch with BS so __syncthreads() covers the full cooperative group.
        uint32_t block_sz = (BlockSize == 1) ? executor_type::ExecutorBlockSize : BlockSize;

        using KArgs = KernelArgs<HolderChainType, std::remove_reference_t<TaskPathType>, BlockSize, TaskIndex, InitialArgsTuple, N_DIMS, Args...>;
        KArgs kargs{
            {},   // detail::FanoutSizes base: filled below for multi-dim fan-outs
            this->args,
            this->holder_chain,
            this->task_path_ptr,
            this->reducer_ptr,
            this->future_ptr,
            this->carry_ptr,
            this->parent_reducer_ptr
        };
        if constexpr (N_DIMS > 1)
            for (uint32_t d = 0; d < N_DIMS; ++d) kargs.coord_sizes[d] = this->dims.dimensions[d];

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
#ifdef ANDES_STATS
            executor->stats_record_typed_kernel(executor_type::TYPED_KIND_REDUCE,
                &typed_reduce_kernel<KArgs, executor_type>, block_sz, total_smem);
#endif

            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (this->reducer_ptr != nullptr) {
                    this->reducer_ptr->try_finalize();
                }
                // ANDES_REDUCE_CHAIN: tail-launch the result continuation instead of
                // parking it for the holder drain (see reduce_tail_chainable). Only a
                // single-contributor reducer qualifies: the tail launch waits for THIS
                // grid tree, whereas the drain waits for the whole round.
                bool chained = false;
                if constexpr (reduce_tail_chainable) {
                    if (this->parent_reducer_ptr == nullptr && this->carry_ptr == nullptr &&
                        executor->try_take_inline_launch(round)) {
                        unsigned int* chain_slot_busy = nullptr;
                        void* slot = this->task_path_ptr->claim_chain_slot(&chain_slot_busy);
                        auto* next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                            make_arg_pack(), this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                            nullptr, slot);
                        if (slot != nullptr && static_cast<void*>(next) != slot) { atomicExch(chain_slot_busy, 0u); chain_slot_busy = nullptr; }
                        if (next != nullptr) {
                            next->inline_slots_held = (uint8_t)(1u + this->inline_slots_held);
                            // The continuation spawns nothing, so (unlike a close-stage chain) a
                            // run-mode seed need not start the controller for it; a running
                            // controller waits for chain_pending before ending the run.
                            atomicAdd(&executor->chain_pending, 1u);
                            __threadfence();
                            typed_chain_continue_kernel<executor_type><<<1, 1, executor->smem_bytes, cudaStreamTailLaunch>>>(
                                next, executor, round, chain_slot_busy);
                            ANDES_STATS_INC(stats_cdp_launches);
                            ANDES_FPROF_COUNT(K_INLINE_LAUNCH);
                            chained = true;
                        } else if (chain_slot_busy != nullptr) {
                            atomicExch(chain_slot_busy, 0u);
                        }
                    }
                }
                if (!chained) {
                    auto* next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        make_arg_pack(), this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true);
                    if (next) executor->defer(next);
                }
            }
        } else if constexpr (has_scan_close) {
            constexpr size_t S = scan_holder_index<HolderChainType>();
            using scan_value_t = typename HolderChainType::template holder_at<S>::lambda_type::value_type;
            constexpr size_t run_count = HolderChainType::num_holders - 1;
            using close_output = typename CloseOutputType<0, run_count, HolderChainType, ArgPack<Args...>>::type;
            void* close_dest = nullptr;
            GpuTaskBase* next = nullptr;
            const bool elide_tail = this->template can_elide_close_tail<close_output>();
            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (!elide_tail) {
                    close_output default_args{};
                    next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        default_args, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                        &close_dest);
                }
            }
            constexpr uint32_t declared_smem = std::remove_reference_t<TaskPathType>::declared_smem;
            const uint32_t eff_smem = (declared_smem == flow_smem_unset) ? smem_bytes : declared_smem;
            constexpr uint32_t IPT = scan_items_per_thread<scan_value_t>();
            const uint64_t tile = (uint64_t)block_sz * IPT;
            const uint64_t n_tiles = (n_logical_tasks + tile - 1) / tile;
            if (n_tiles > 0) {
                const uint64_t bytes = scan_align16(sizeof(ScanScratchHeader)) + scan_align16(n_tiles * 8)
                                     + 2 * scan_align16(n_tiles * sizeof(scan_value_t));
                ScanScratchHeader* scr = nullptr;
                uint32_t cached = 0;
                bool fresh = true;
                if (atomicCAS(&andes_scan_cache.busy, 0u, 1u) == 0u) {     // own the cache
                    __threadfence();
                    if (andes_scan_cache.bytes < bytes) {                 // grow (rare: first / larger scan)
                        if (andes_scan_cache.ptr) andes::global_free(andes_scan_cache.ptr);
                        unsigned long long cap = bytes < (1ull << 16) ? (1ull << 16) : bytes + bytes / 2;
                        andes_scan_cache.ptr = andes::global_malloc(cap);
                        andes_scan_cache.bytes = andes_scan_cache.ptr ? cap : 0ull;
                    } else {
                        fresh = false;
                    }
                    if (andes_scan_cache.ptr) {
                        scr = static_cast<ScanScratchHeader*>(andes_scan_cache.ptr); cached = 1;
                        // a wide-value scan leaves random 62-bit tags behind: clear before packed use
                        if (scan_packed_status<scan_value_t>() && !andes_scan_cache.packed) fresh = true;
                        andes_scan_cache.packed = scan_packed_status<scan_value_t>() ? 1u : 0u;
                    }
                    else atomicExch(&andes_scan_cache.busy, 0u);
                }
                if (!scr) { scr = static_cast<ScanScratchHeader*>(andes::global_malloc(bytes)); fresh = true; }
                andes_assert(scr != nullptr, "scan: scratch allocation failed (", bytes, " bytes)\n");
                scr->tile_ctr = 0; scr->exit_ctr = 0; scr->n_tiles = (uint32_t)n_tiles; scr->cached = cached;
                if constexpr (scan_packed_status<scan_value_t>()) {
                    // 30-bit per-launch epoch in the packed word. Fresh memory (and a
                    // wrapped epoch) is cleared once so no stale word can match.
                    unsigned long long e = (atomicAdd(&andes_scan_launch_seq, 1ull) + 1ull) & 0x3fffffffull;
                    if (e == 0) { e = 1; fresh = true; }
                    scr->tag = e;
                    if (fresh) {
                        unsigned long long* fl = reinterpret_cast<unsigned long long*>(reinterpret_cast<char*>(scr) + scan_align16(sizeof(ScanScratchHeader)));
                        for (uint64_t i = 0; i < n_tiles; ++i) fl[i] = 0ull;
                    }
                } else {
                    // splitmix64 of a launch counter: distinct per launch, and arbitrary stale
                    // memory matches it with probability ~2^-62.
                    unsigned long long z = atomicAdd(&andes_scan_launch_seq, 1ull) + 0x9E3779B97F4A7C15ull;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
                    scr->tag = (z & ~3ull) | 4ull;
                }
                __threadfence();
                detail::stash_prepare<run_count - 1, typename CloseOutputType<0, run_count - 1, HolderChainType, ArgPack<Args...>>::type>(
                    kargs, n_logical_tasks);
                const uint32_t total_smem = (uint32_t)scan_align16((uint64_t)scan_pad((uint32_t)tile) * sizeof(scan_value_t)) + eff_smem;
                typed_scan_kernel<KArgs, executor_type><<<(uint32_t)n_tiles, block_sz, total_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, close_dest, scr, eff_smem);
                ANDES_STATS_INC(stats_cdp_launches);
                ANDES_FPROF_COUNT(K_TYPED_LAUNCH);
            }
            if (next) {
#if ANDES_CLOSE_DIRECT_SUBMIT
                // Same rule as the typed CLOSE path: with no SUBFLOW / DEVICE_SUBFLOW
                // in the path, readiness is already decided, so submit next round
                // directly instead of parking for a holder-queue drain.
                using lc_chain = typename ConvertTupleToHolderChain<
                    typename std::remove_reference_t<TaskPathType>::injected_chain_type>::type;
                constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                             lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                }(std::make_index_sequence<lc_chain::num_holders>{});
                if (!path_has_subflow && next->ready() && !next->any_input_skipped())
                    { executor->submit(next, round); ANDES_FPROF_COUNT(K_DIRECT_SUBMIT); }
                else
#endif
                    executor->defer(next);
            }
            if (elide_tail && this->reducer_ptr != nullptr) {
                // The kernel touches the close metadata only through close_dest,
                // which is null here, so it can go now (the elided
                // CLOSE_PASSTHROUGH would have freed exactly this).
                andes::global_free(this->reducer_ptr);
                this->reducer_ptr = nullptr;
            }
        } else if constexpr (has_rbk_close) {
            constexpr size_t run_count = HolderChainType::num_holders - 1;
            constexpr size_t S_ = rbk_holder_index<HolderChainType>();
            using Red = typename HolderChainType::template holder_at<S_>::lambda_type;
            using V = typename Red::value_type;
            using close_output = typename CloseOutputType<0, run_count, HolderChainType, ArgPack<Args...>>::type;
            void* close_dest = nullptr;
            GpuTaskBase* next = nullptr;
            const bool elide_tail = this->template can_elide_close_tail<close_output>();
            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (!elide_tail) {
                    close_output default_args{};
                    next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        default_args, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                        &close_dest);
                }
            }
            constexpr uint32_t declared_smem = std::remove_reference_t<TaskPathType>::declared_smem;
            const uint32_t eff_smem = (declared_smem == flow_smem_unset) ? smem_bytes : declared_smem;
            andes_assert(n_logical_tasks < (1ull << 31), ".reduce_by_key(): at most 2^31-1 tasks\n");
            if (n_logical_tasks > 0) {
                const uint64_t bytes = rbk_scratch_bytes<V>(n_logical_tasks) + scan_align16(sizeof(KArgs));   // + kargs stash
                RbkScratchHeader* scr = nullptr;
                uint32_t cached = 0;
                if (atomicCAS(&andes_rbk_cache.busy, 0u, 1u) == 0u) {     // own the cache
                    __threadfence();
                    if (andes_rbk_cache.bytes < bytes) {                  // grow (rare)
                        if (andes_rbk_cache.ptr) andes::global_free(andes_rbk_cache.ptr);
                        const unsigned long long cap = bytes + bytes / 4;
                        andes_rbk_cache.ptr = andes::global_malloc(cap);
                        andes_rbk_cache.bytes = andes_rbk_cache.ptr ? cap : 0ull;
                    }
                    if (andes_rbk_cache.ptr) { scr = static_cast<RbkScratchHeader*>(andes_rbk_cache.ptr); cached = 1; }
                    else atomicExch(&andes_rbk_cache.busy, 0u);
                }
                if (!scr) scr = static_cast<RbkScratchHeader*>(andes::global_malloc(bytes));
                andes_assert(scr != nullptr, ".reduce_by_key(): scratch allocation failed (", bytes, " bytes)\n");
                scr->m = 0; for (int i = 0; i < 4; ++i) scr->exit_ctr[i] = 0; scr->out_ctr = 0;
                scr->n = (uint32_t)n_logical_tasks; scr->cap = 0; scr->cached = cached; scr->special_used = 0; scr->table_private = 0;
                scr->overflow = 0; scr->gen = 0;
                for (int i = 0; i < 256; ++i) scr->hll[i] = 0;
                __threadfence();
                constexpr uint32_t tile = rbk_tile_for<V>();
                const uint64_t n_tiles = (n_logical_tasks + tile - 1) / tile;
                const uint64_t persist = (uint64_t)executor->num_sms * ANDES_RBK_BLOCKS_PER_SM;
                const uint32_t blocks = (uint32_t)(n_tiles < persist ? n_tiles : persist);
                detail::stash_prepare<run_count - 1, typename CloseOutputType<0, run_count - 1, HolderChainType, ArgPack<Args...>>::type>(
                    kargs, n_logical_tasks);
                typed_rbk_produce_kernel<KArgs, executor_type><<<blocks, rbk_bt, eff_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, scr, close_dest, eff_smem);
                ANDES_STATS_INC(stats_cdp_launches);
                ANDES_FPROF_COUNT(K_TYPED_LAUNCH);
            }
            if (next) {
#if ANDES_CLOSE_DIRECT_SUBMIT
                using lc_chain = typename ConvertTupleToHolderChain<
                    typename std::remove_reference_t<TaskPathType>::injected_chain_type>::type;
                constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                             lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                }(std::make_index_sequence<lc_chain::num_holders>{});
                if (!path_has_subflow && next->ready() && !next->any_input_skipped())
                    { executor->submit(next, round); ANDES_FPROF_COUNT(K_DIRECT_SUBMIT); }
                else
#endif
                    executor->defer(next);
            }
            if (elide_tail && this->reducer_ptr != nullptr) {
                andes::global_free(this->reducer_ptr);
                this->reducer_ptr = nullptr;
            }
        } else if constexpr (has_sort_close) {
            constexpr size_t run_count = HolderChainType::num_holders - 1;
            using close_output = typename CloseOutputType<0, run_count, HolderChainType, ArgPack<Args...>>::type;
            void* close_dest = nullptr;
            GpuTaskBase* next = nullptr;
            const bool elide_tail = this->template can_elide_close_tail<close_output>();
            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (!elide_tail) {
                    close_output default_args{};
                    next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        default_args, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                        &close_dest);
                }
            }
            constexpr uint32_t declared_smem = std::remove_reference_t<TaskPathType>::declared_smem;
            const uint32_t eff_smem = (declared_smem == flow_smem_unset) ? smem_bytes : declared_smem;
            // n >= 2^32: the BIG kernels (64-bit positions / counts, 34-bit status counts)
            andes_assert(n_logical_tasks < (1ull << 34), ".sort(): at most 2^34-1 keys\n");
            if (n_logical_tasks > 0)
                detail::stash_prepare<run_count - 1, typename CloseOutputType<0, run_count - 1, HolderChainType, ArgPack<Args...>>::type>(
                    kargs, n_logical_tasks);
            if (n_logical_tasks > 0 && n_logical_tasks <= sort_tile) {
                typed_sort_small_kernel<KArgs, executor_type><<<1, sort_bt, eff_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, close_dest, eff_smem);
                ANDES_STATS_INC(stats_cdp_launches);
                ANDES_FPROF_COUNT(K_TYPED_LAUNCH);
            } else if (n_logical_tasks >= (uint64_t)(ANDES_SORT_BIG_MIN)) {
                constexpr size_t S_ = sort_holder_index<HolderChainType>();
                using SortKV_ = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S_, LightCtx<1, executor_type, KArgs::n_dims>,
                                       std::decay_t<decltype(kargs.args)>>;
                SortScratchHeader* scr = sort_scratch_acquire(n_logical_tasks, SortKV_::has_value, SortKV_::wide, true);
                const uint64_t want = (n_logical_tasks + sort_bt * ANDES_SORT_HIST_IPT - 1) / (sort_bt * ANDES_SORT_HIST_IPT);
                const uint64_t cap_blocks = (uint64_t)executor->num_sms * 16u;
                const uint32_t blocks = (uint32_t)(want < cap_blocks ? want : cap_blocks);
                typed_sort_produce_kernel<KArgs, executor_type, true><<<blocks, sort_bt, eff_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, scr, close_dest, eff_smem);
                ANDES_STATS_INC(stats_cdp_launches);
                ANDES_FPROF_COUNT(K_TYPED_LAUNCH);
            } else if (n_logical_tasks > 0) {
                constexpr size_t S_ = sort_holder_index<HolderChainType>();
                using SortKV_ = SortKV<std::decay_t<decltype(kargs.holder_chain)>, S_, LightCtx<1, executor_type, KArgs::n_dims>,
                                       std::decay_t<decltype(kargs.args)>>;
                constexpr bool payload = SortKV_::has_value;
                constexpr bool wide = SortKV_::wide;
                SortScratchHeader* scr = sort_scratch_acquire(n_logical_tasks, payload, wide);
                const uint64_t want = (n_logical_tasks + sort_bt * ANDES_SORT_HIST_IPT - 1) / (sort_bt * ANDES_SORT_HIST_IPT);
                const uint64_t cap_blocks = (uint64_t)executor->num_sms * 16u;
                const uint32_t blocks = (uint32_t)(want < cap_blocks ? want : cap_blocks);
                const uint64_t work = (n_logical_tasks + sort_tile - 1) / sort_tile;
                bool launched = false;
                if constexpr (!wide) {           // the single-grid fused path is 32-bit keys only
                    if (ANDES_SORT_FUSED && work <= (uint64_t)executor->num_sms * ANDES_SORT_FUSED_MAX_TILES_PER_SM) {
                        const uint64_t fcap = (uint64_t)executor->num_sms * ANDES_SORT_FUSED_BPS;
                        const uint32_t fblocks = (uint32_t)(work < fcap ? work : fcap);
                        typed_sort_fused_kernel<KArgs, executor_type><<<fblocks, sort_bt, eff_smem, cudaStreamFireAndForget>>>(
                            kargs, executor, n_logical_tasks, scr, close_dest, eff_smem);
                        launched = true;
                    }
                }
                if (!launched) {
                    typed_sort_produce_kernel<KArgs, executor_type><<<blocks, sort_bt, eff_smem, cudaStreamFireAndForget>>>(
                        kargs, executor, n_logical_tasks, scr, close_dest, eff_smem);
                }
                ANDES_STATS_INC(stats_cdp_launches);
                ANDES_FPROF_COUNT(K_TYPED_LAUNCH);
            }
            if (next) {
#if ANDES_CLOSE_DIRECT_SUBMIT
                using lc_chain = typename ConvertTupleToHolderChain<
                    typename std::remove_reference_t<TaskPathType>::injected_chain_type>::type;
                constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                             lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                }(std::make_index_sequence<lc_chain::num_holders>{});
                if (!path_has_subflow && next->ready() && !next->any_input_skipped())
                    { executor->submit(next, round); ANDES_FPROF_COUNT(K_DIRECT_SUBMIT); }
                else
#endif
                    executor->defer(next);
            }
            if (elide_tail && this->reducer_ptr != nullptr) {
                andes::global_free(this->reducer_ptr);
                this->reducer_ptr = nullptr;
            }
        } else if constexpr (has_sortcmp_close) {
            constexpr size_t run_count = HolderChainType::num_holders - 1;
            using close_output = typename CloseOutputType<0, run_count, HolderChainType, ArgPack<Args...>>::type;
            void* close_dest = nullptr;
            GpuTaskBase* next = nullptr;
            const bool elide_tail = this->template can_elide_close_tail<close_output>();
            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (!elide_tail) {
                    close_output default_args{};
                    next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        default_args, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                        &close_dest);
                }
            }
            constexpr uint32_t declared_smem = std::remove_reference_t<TaskPathType>::declared_smem;
            const uint32_t eff_smem = (declared_smem == flow_smem_unset) ? smem_bytes : declared_smem;
            andes_assert(n_logical_tasks < (1ull << 31), ".sort_comparator(): at most 2^31-1 elements\n");
            if (n_logical_tasks > 0) {
                detail::stash_prepare<run_count - 1, typename CloseOutputType<0, run_count - 1, HolderChainType, ArgPack<Args...>>::type>(
                    kargs, n_logical_tasks);
                SortCmpScratch* scr = sortcmp_scratch_acquire<KArgs, executor_type>(n_logical_tasks);
                typed_sortcmp_produce_kernel<KArgs, executor_type><<<scr->n_tiles, sortcmp_bt, eff_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, scr, close_dest, eff_smem);
                ANDES_STATS_INC(stats_cdp_launches);
                ANDES_FPROF_COUNT(K_TYPED_LAUNCH);
            }
            if (next) {
#if ANDES_CLOSE_DIRECT_SUBMIT
                using lc_chain = typename ConvertTupleToHolderChain<
                    typename std::remove_reference_t<TaskPathType>::injected_chain_type>::type;
                constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                             lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                }(std::make_index_sequence<lc_chain::num_holders>{});
                if (!path_has_subflow && next->ready() && !next->any_input_skipped())
                    { executor->submit(next, round); ANDES_FPROF_COUNT(K_DIRECT_SUBMIT); }
                else
#endif
                    executor->defer(next);
            }
            if (elide_tail && this->reducer_ptr != nullptr) {
                andes::global_free(this->reducer_ptr);
                this->reducer_ptr = nullptr;
            }
        } else if constexpr (has_close_ending) {
            // Compute the output type of holders before the final CLOSE
            constexpr size_t run_count = HolderChainType::num_holders - 1;
            using close_output = typename CloseOutputType<0, run_count, HolderChainType, ArgPack<Args...>>::type;

            // Pre-create continuation task with correct arg shape; kernel fills in the values
            void* close_dest = nullptr;
            GpuTaskBase* next = nullptr;
            bool chained = false;
            unsigned int* chain_slot_busy = nullptr;
            constexpr bool chain_ok = next_group_chainable && !argpack_has_device_future<close_output>::value;
            const bool elide_tail = this->template can_elide_close_tail<close_output>();
            if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
                if (!elide_tail) {
                    close_output default_args{};
                    void* slot = nullptr;
                    bool chain_take = false;
                    if constexpr (chain_ok) {
                        // A chain link is a device launch like any inline spawn: it must win a
                        // slot of the per-round launch budget, else the stage takes the queued path.
                        chain_take = executor->try_take_inline_launch(round);
                        if (chain_take) slot = this->task_path_ptr->claim_chain_slot(&chain_slot_busy);
                    }
                    next = this->task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                        default_args, this->reducer_ptr, this->future_ptr, this->carry_ptr, this->parent_reducer_ptr, true,
                        &close_dest, slot);
                    // a claimed slot the task did not fit in (it went to the heap) is released now
                    if (slot != nullptr && static_cast<void*>(next) != slot) { atomicExch(chain_slot_busy, 0u); chain_slot_busy = nullptr; }
                    chained = chain_take && next != nullptr;
                    if (chained) next->inline_slots_held = (uint8_t)(1u + this->inline_slots_held);
                }
            }

            uint32_t capped_blocks = n_blocks < executor->max_blocks() ? n_blocks : executor->max_blocks();
            // Per-flow declared dynamic-smem override (.smem<N>()). Unset keeps
            // the conservative executor smem_bytes; a declared value (incl. 0)
            // sizes the launch reservation exactly. Launching with 0 for a
            // flow that never calls ctx.allocate() recovers full CDP2 occupancy
            // (see holder_chain.cuh::flow_smem_unset). The in-kernel allocator
            // capacity is driven from the SAME constant (typed_run_kernel /
            // typed_run_close_blockwise) so the two always agree.
            constexpr uint32_t declared_smem =
                std::remove_reference_t<TaskPathType>::declared_smem;
            const uint32_t eff_smem =
                (declared_smem == flow_smem_unset) ? smem_bytes : declared_smem;
            // One-task-per-block fast path: for a block-cooperative op (BlockSize>1
            // => blockDim==BS, exactly one logical task per CUDA block) where every
            // task maps to its own block (n_logical_tasks <= capped_blocks), launch
            // the no-loop kernel so grid-stride bookkeeping never goes live across
            // the functor (raises occupancy — see TYPED_RUN_KERNEL_OPT.md). Falls
            // back to the grid-stride kernel otherwise (BS==1, or more tasks than
            // blocks so a block must handle several tasks).
            if constexpr (BlockSize > 1) {
                if (n_logical_tasks >= 1 && n_logical_tasks <= (uint64_t)capped_blocks) {
                    typed_run_close_blockwise<KArgs, executor_type><<<(uint32_t)n_logical_tasks, block_sz, eff_smem, cudaStreamFireAndForget>>>(
                        kargs, executor, n_logical_tasks, close_dest);
#ifdef ANDES_STATS
                    executor->stats_record_typed_kernel(executor_type::TYPED_KIND_CLOSE_BLOCKWISE,
                        &typed_run_close_blockwise<KArgs, executor_type>, block_sz, eff_smem);
#endif
                } else {
                    typed_run_kernel<KArgs, executor_type><<<capped_blocks, block_sz, eff_smem, cudaStreamFireAndForget>>>(
                        kargs, executor, n_logical_tasks, close_dest);
#ifdef ANDES_STATS
                    executor->stats_record_typed_kernel(executor_type::TYPED_KIND_CLOSE_GRIDSTRIDE,
                        &typed_run_kernel<KArgs, executor_type>, block_sz, eff_smem);
#endif
                }
            } else {
                ANDES_CTRL_STAMP(16);
                typed_run_kernel<KArgs, executor_type><<<capped_blocks, block_sz, eff_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, close_dest);
                ANDES_CTRL_STAMP(17);
#ifdef ANDES_STATS
                executor->stats_record_typed_kernel(executor_type::TYPED_KIND_CLOSE_GRIDSTRIDE,
                    &typed_run_kernel<KArgs, executor_type>, block_sz, eff_smem);
#endif
            }
            ANDES_STATS_INC(stats_cdp_launches);
            ANDES_FPROF_COUNT(K_TYPED_LAUNCH);

            if constexpr (chain_ok) {
                if (chained) {
                    // Run the continuation once the typed kernel above is done (tail launch).
                    atomicAdd(&executor->chain_pending, 1u);
                    executor->note_seed_run_queued();   // a run-mode seed must still start round 0
                    __threadfence();
                    typed_chain_continue_kernel<executor_type><<<1, 1, executor->smem_bytes, cudaStreamTailLaunch>>>(
                        next, executor, round, chain_slot_busy);
#ifdef ANDES_DEBUG
                    {
                        // Same check as the process-kernel launch: a dropped device launch
                        // (pending-launch buffer full, smem over the cap) is otherwise silent.
                        // Covers the typed launch above too (nothing in between resets it).
                        const cudaError_t err_after = cudaGetLastError();
                        if (err_after != cudaSuccess)
                            printf("CDP launch FAILED: typed stage + chain continuation (TaskIndex=%u, n_tasks=%llu, "
                                   "blocks=%u, smem=%u, round=%u) -> cudaError=%d (%s)\n",
                                   (unsigned)TaskIndex, (unsigned long long)n_logical_tasks, capped_blocks,
                                   executor->smem_bytes, round, (int)err_after, cudaGetErrorString(err_after));
                    }
#endif
                    ANDES_STATS_INC(stats_cdp_launches);
                    next = nullptr;
                }
            }
            if (next) {
#if ANDES_CLOSE_DIRECT_SUBMIT
                // The holder-queue drain would submit `next` once ready() holds
                // and no input is skipped. With no reducer, ready() depends only
                // on DeviceFuture inputs, and resolved/skipped are monotonic —
                // so if both already hold here, the drain's decision is fixed
                // and parking `next` costs a whole extra round for nothing.
                // Submitting to `round` makes it run next round, after this
                // round's grid tree (incl. the close kernel writing close_dest)
                // has completed — the same ordering every for_each child uses.
                // reducer_ptr here is this stage's own CloseMetadata (built by
                // the injected BUILD_METADATA of this TaskPath); only SUBFLOW /
                // DEVICE_SUBFLOW ever raise pending_defers, and only on the
                // running task's own reducer. With neither op anywhere in the
                // path, pending_defers cannot rise after this point.
                using lc_chain = typename ConvertTupleToHolderChain<
                    typename std::remove_reference_t<TaskPathType>::injected_chain_type>::type;
                constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                    return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                             lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                }(std::make_index_sequence<lc_chain::num_holders>{});
                if (!path_has_subflow && next->ready() && !next->any_input_skipped())
                    { executor->submit(next, round); ANDES_FPROF_COUNT(K_DIRECT_SUBMIT); }
                else
#endif
                    executor->defer(next);
            }
            if (elide_tail && this->reducer_ptr != nullptr) {
                // The kernel touches the close metadata only through close_dest,
                // which is null here, so it can go now (the elided
                // CLOSE_PASSTHROUGH would have freed exactly this).
                andes::global_free(this->reducer_ptr);
                this->reducer_ptr = nullptr;
            }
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

    // Create + defer the "continuation that waits on `future`" task for the
    // next fused group. This is the identical wiring every future producer
    // (SUBFLOW, DEVICE_SUBFLOW) uses when a downstream group exists: pack the
    // future as the continuation's input, thread the reducer/future/carry/
    // parent-reducer/is_first state through createNextTask, propagate the
    // deterministic-reduce/aggregate view bookkeeping, and defer. Centralizing
    // it keeps the 6-arg createNextTask call + 5-field det-view copy in one
    // place so a producer can't wire it subtly wrong. The caller still owns the
    // else/end-of-chain path (chained_future + reducer accounting), which
    // differs per operation. Returns the deferred continuation task.
    template<typename Ctx, typename FuturePtr>
    __device__ GpuTaskBase* defer_future_continuation(Ctx& ctx, FuturePtr future) {
        auto continuation_args = make_arg_pack(future);
        auto* continuation_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
            continuation_args,
            ctx.current_task->reducer_ptr,
            this->future_ptr,
            ctx.current_task->carry_ptr,
            ctx.current_task->parent_reducer_ptr,
            ctx.is_first);
        andes_assert(continuation_task != nullptr, "global_malloc returned nullptr for future continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
        // Propagate deterministic_reduce/aggregate view + chain state so a
        // downstream DET_REDUCE/DET_AGGREGATE can find its slot. At most one of
        // det_view_array / det_aggregate_view is non-null in any given flow.
        continuation_task->det_view_array     = ctx.current_task->det_view_array;
        continuation_task->det_aggregate_view = ctx.current_task->det_aggregate_view;
        continuation_task->det_view_slot_idx  = ctx.current_task->det_view_slot_idx + ctx.get_task_id() * SLOTS_PER_CHILD;
        continuation_task->det_subtask_count  = ctx.det_subtask_count;
        continuation_task->det_subtask_chain  = ctx.det_subtask_chain;
        ctx.executor->defer(continuation_task);
        return continuation_task;
    }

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
            if constexpr (has_group_kernel) {
                // A scan group dispatched on the generic path (small N / multi-task
                // round): logical task 0 launches the single-pass scan kernel over
                // all n_threads_in_task tasks; nobody runs the chain here.
                if (tid == 0 && block_id == 0) {
                    using executor_type = std::remove_reference_t<decltype(*ctx.executor)>;
                    uint32_t bs = executor_type::ExecutorBlockSize;
                    uint64_t blocks = (this->n_threads_in_task + bs - 1) / bs;
                    this->launch_custom_kernel((void*)ctx.executor, round, this->n_threads_in_task,
                                               (uint32_t)(blocks ? blocks : 1), ctx.executor->smem_bytes);
                }
                return false;
            } else {
            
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
                // If this is the last task and we have a future, write results to it.
                // Gate on block_id == 0: with BlockSize > 1, all cooperating threads
                // arrive here with identical `results`; the set() itself is set-once
                // (safe under race) but the flow-managed-free path below would race
                // between threads, freeing the future before another thread's set()
                // has propagated through chained_future. Only thread 0 does the
                // bookkeeping; the others bail out.
                if constexpr (TaskIndex + 1 >= TaskPathType::task_count) {
                    if (this->future_ptr != nullptr && block_id == 0) {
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

                // Parent-reducer "I'm done" signal. With block_size > 1,
                // multiple cooperating threads run this branch; only one
                // of them must decrement, otherwise the parent reducer
                // sees a "completed" count higher than the number of
                // logical tasks and finalizes early with identity. The
                // future-write block above is already gated on block_id;
                // gate this decrement the same way for the same reason.
                if constexpr (TaskIndex + 1 >= TaskPathType::task_count) {
                    if (this->parent_reducer_ptr != nullptr && block_id == 0) {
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
                    if (this->parent_reducer_ptr != nullptr && block_id == 0) {
                        atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
                    }
                }
            }

            //printf("FlowTask::run() END: round=%u, tid=%llu\n", round, tid);
            return ctx.filter_passed;
            }  // end !has_scan_close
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
            using ArgType = andes::pack_element_t<Index, Args...>;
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
            using ArgType = andes::pack_element_t<Index, Args...>;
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

    // Finalize an aggregate_by_key segment: either spawn the continuation that
    // consumes the built hash table, or — when aggregate_by_key is the terminal
    // operation (no downstream group) — resolve the flow directly. Called by the
    // single should_finalize winner from both the scalar and LocalVector abk
    // paths. Factored out so the terminal guard lives in one place.
    template<typename MetaT, typename Context>
    __device__ void finalize_aggregate_by_key(MetaT* meta, Context& ctx) {
        if constexpr (TaskIndex + 1 < std::remove_reference_t<TaskPathType>::task_count) {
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
        } else {
            // Terminal aggregate_by_key: no downstream group consumes the table.
            // finalize_with_result() traces the abk output as
            // CudaTuple<AggregateHashTable<K,V>*> (see flow_types.cuh), so hand
            // the table pointer to the result future. A plain finalize() leaves
            // future_ptr null — the table was built for its side effects and
            // nothing more is owed. Mirror run()'s end-of-chain bookkeeping:
            // balance any parent-reducer defer since this is the final group.
            if (this->future_ptr != nullptr) {
                using ResultTuple = CudaTuple<decltype(meta->get_table())>;
                using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                using FutureValueType = typename std::remove_pointer<FutureType>::type;
                auto* future = reinterpret_cast<FutureValueType*>(this->future_ptr);
                future->set(wrap(meta->get_table()));
                if (future->flow_managed && future->chained_future != nullptr) {
                    if (andes::claim_framework_slot(future, future->fw_slot)) {
                        andes::global_free(future);
                    }
                }
            }
            if (this->parent_reducer_ptr != nullptr) {
                atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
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
            else if constexpr (holder.operation == operator_type::UNWRAP_OR
                               || holder.operation == operator_type::WRAP_IN) {
                // Pure monad-boundary value transformers — one-in, one-out,
                // no filtering. Same shape as TRANSFORM through apply_holder.
                auto result = apply_holder(holder, current_args, ctx);
                if constexpr (is_arg_pack_v<decltype(result)>) {
                    return execute_chain<Index + 1>(result, ctx);
                } else {
                    auto wrapped_result = make_arg_pack(result);
                    return execute_chain<Index + 1>(wrapped_result, ctx);
                }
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

                    // Hyperreducer cleanup: when the chain has a downstream
                    // DETERMINISTIC_REDUCE, our DET_REDUCE op would have
                    // claimed this thread's body + subtree slots in the
                    // DetView. Since we're returning early, do that claim
                    // here. If our decrement brings the view's pending to
                    // zero, kick off the JoinTask so the eventual root fold
                    // still fires.
                    if (ctx.get_block_rank() == 0) {
                        using injected_ft = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                        using full_ft = typename ConvertTupleToHolderChain<injected_ft>::type;
                        constexpr size_t det_idx_ft =
                            FindDeterministicReduceIndex<full_ft, 0, full_ft::num_holders>::value;
                        if constexpr (det_idx_ft < full_ft::num_holders) {
                            using det_holder_ft = typename full_ft::template holder_at<det_idx_ft>;
                            using det_reducer_ft = std::decay_t<decltype(det_holder_ft::lambda)>;
                            using det_value_ft = typename det_reducer_ft::value_type;
                            auto* view = static_cast<DetView<det_value_ft>*>(ctx.current_task->det_view_array);
                            auto* chain = static_cast<SubtreeChain<det_value_ft>*>(ctx.det_subtask_chain);
                            // Two cases — mirror DET_REDUCE op's logic but skip the body
                            // value write (slot stays at identity, since filter rejected):
                            //   (a) No subtasks (chain == nullptr): claim body+subtree
                            //       in one atomicSub by view->slots_per_child.
                            //   (b) Subtasks present (chain != nullptr): claim only the
                            //       body slot (1) and release the body token on the chain.
                            //       Subtask folds + chain merge fill the subtree slot.
                            //       This case only fires with slots_per_child==2 — a
                            //       simple-segment view (slots_per_child==1) has no
                            //       RECURSE between FOR_EACH and DET_REDUCE.
                            const uint32_t spc = (view != nullptr) ? view->slots_per_child : 2u;
                            uint32_t dec = (chain == nullptr) ? spc : 1u;
                            bool view_done = false;
                            if (view != nullptr) {
                                uint32_t prev = atomicSub(&view->pending, dec);
                                view_done = (prev == dec);
                            }
                            if (chain != nullptr) {
                                uint32_t prev_chain = atomicSub(&chain->pending, 1u);
                                if (prev_chain == 1u) {
                                    // We released the last chain token — run the inline
                                    // merge: fold chain slots into the subtree slot,
                                    // then atomicSub view.pending by 1.
                                    uint64_t body_slot_idx = ctx.current_task->det_view_slot_idx + ctx.get_task_id() * spc;
                                    det_value_ft acc = chain->identity;
                                    uint32_t total = chain->count;
                                    SubtreeChunk<det_value_ft>* cur = chain->head;
                                    uint32_t i = 0;
                                    while (cur != nullptr && i < total) {
                                        uint32_t in_chunk = total - i;
                                        if (in_chunk > SubtreeChunk<det_value_ft>::CAPACITY) {
                                            in_chunk = SubtreeChunk<det_value_ft>::CAPACITY;
                                        }
                                        for (uint32_t k = 0; k < in_chunk; ++k) {
                                            acc = det_reducer_ft::combine(acc, cur->slots[k]);
                                        }
                                        i += in_chunk;
                                        auto* next_chunk = cur->next;
                                        andes::global_free(cur);
                                        cur = next_chunk;
                                    }
                                    view->slots()[body_slot_idx + 1u] =
                                        det_reducer_ft::combine(view->slots()[body_slot_idx + 1u], acc);
                                    __threadfence();
                                    uint32_t prev_subtree = atomicSub(&view->pending, 1u);
                                    if (prev_subtree == 1u) view_done = true;
                                    andes::global_free(chain);
                                }
                            }
                            if (view != nullptr && view_done) {
                                // We brought view->pending to 0 — fire the inline-fold-
                                // or-JoinTask cascade on this view, same as the main
                                // DETERMINISTIC_REDUCE handler. The cascade epilogue
                                // creates a continuation FlowTask at ContinuationIndex
                                // (the EXTRACT_REDUCER_RESULT group). When filter and
                                // det_reduce sit in the SAME fused group, TaskIndex+1
                                // points at that continuation. When filter sits in an
                                // EARLIER group (e.g. for_each.filter.recurse.det_reduce
                                // or for_each.filter.for_each.det_reduce), TaskIndex+1
                                // is the group right after the filter, not the group
                                // after det_reduce — using it would spawn the JoinTask's
                                // continuation at the wrong FlowTask group with an
                                // incompatible InitialArgsTuple. Resolve det_reduce's
                                // actual group via GetGroupContainingHolder so the
                                // ContinuationIndex is correct for both layouts.
                                constexpr size_t det_reduce_group_filter =
                                    std::remove_reference_t<TaskPathType>::template GetGroupContainingHolder<det_idx_ft>::value;
                                constexpr size_t det_reduce_continuation_idx =
                                    det_reduce_group_filter + 1;
                                using JoinTask = DeterministicJoinTask<
                                    det_reducer_ft,
                                    std::remove_reference_t<TaskPathType>,
                                    det_reduce_continuation_idx,
                                    InitialArgsTuple,
                                    std::decay_t<decltype(current_args)>,
                                    std::remove_reference_t<decltype(*ctx.executor)>>;
                                auto* det_meta = static_cast<DeterministicReducerMetadata<det_reducer_ft>*>(
                                    ctx.current_task->reducer_ptr);
                                JoinTask::fold_view_or_spawn(
                                    view, det_meta, task_path_ptr, ctx.executor,
                                    current_args, /*guaranteed_first=*/ctx.is_first,
                                    ctx.round,
                                    this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                    this->parent_reducer_ptr, ctx.is_first);
                            }
                        }
                    }

                    // Cleanup mirror for downstream DETERMINISTIC_AGGREGATE.
                    // Generic: works for ANY chain shape where DET_AGGREGATE
                    // appears downstream of this FILTER, including chains
                    // with TRANSFORM / RECURSE / SUBFLOW / WHILE_LOOP /
                    // nested FOR_EACH between filter and det_agg.
                    //
                    // The trick: walk the injected chain forward from
                    // THIS filter's position with the live `current_args`
                    // type as the starting state. That gives us each
                    // downstream holder's input arg types — including the
                    // det_agg lambda's input args — which is what we need
                    // to deduce its return type. This succeeds where the
                    // spawn-site-style "walk from index 0 with the group's
                    // InitialArgsTuple" approach fails (group-local args
                    // aren't the right starting state for index 0 of the
                    // full chain).
                    //
                    // Phase 1 scalar still doesn't need any pending-counter
                    // work: its lock-free finalize is pre-queued at the
                    // FOR_EACH spawn (round R+2) and reads all N slots
                    // blindly. The SegmentHasFilter gate at the spawn
                    // site re-enables the slot pre-zero so filtered
                    // positions read as the default value.
                    if (ctx.get_block_rank() == 0) {
                        using injected_filter_chain = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                        using full_filter_chain = typename ConvertTupleToHolderChain<injected_filter_chain>::type;
                        constexpr size_t agg_idx_filter =
                            FindDeterministicAggregateIndex<full_filter_chain, 0, full_filter_chain::num_holders>::value;
                        if constexpr (agg_idx_filter < full_filter_chain::num_holders) {
                            // Locate this filter's position in the injected
                            // chain. GetInjectedStartIndex<TaskIndex> gives
                            // the offset of this group's first holder; add
                            // the in-group Index to get the absolute index.
                            constexpr size_t filter_idx_injected =
                                std::remove_reference_t<TaskPathType>::template GetInjectedStartIndex<TaskIndex>::value
                                + Index;
                            // Convert ArgPack<...> → CudaTuple<...> for
                            // the chain-walk seed (DetermineOriginalArguments
                            // operates on CudaTuple types).
                            using filter_current_args_tuple =
                                typename std::decay_t<decltype(current_args)>::as_tuple_type;
                            using pairs_from_filter =
                                typename DetermineOriginalArguments<full_filter_chain, DummyContext,
                                                                    filter_idx_injected,
                                                                    filter_current_args_tuple>::type;
                            // Pairs are indexed from 0 starting at
                            // filter_idx_injected. Det_agg's pair is at
                            // offset (agg_idx_filter - filter_idx_injected).
                            constexpr size_t agg_pair_offset =
                                agg_idx_filter - filter_idx_injected;
                            using agg_input_args =
                                typename GetInputTypesAt<pairs_from_filter, agg_pair_offset>::type;
                            using agg_holder =
                                typename full_filter_chain::template holder_at<agg_idx_filter>;
                            using agg_lambda_return =
                                typename ApplyArgsToHolderWithContext<agg_holder, DummyContext, agg_input_args>::type;
                            using agg_element_filter =
                                typename det_agg_element_of<agg_lambda_return>::type;
                            constexpr bool agg_is_vec_filter =
                                is_local_vector_ptr<agg_lambda_return>::value;
                            constexpr bool agg_needs_subtree_filter =
                                AggregateNeedsSubtreeSlots<full_filter_chain, agg_idx_filter>::value;
                            constexpr bool agg_needs_stride2_filter =
                                AggregateNeedsStride2<full_filter_chain, agg_idx_filter>::value;

                            // The cascade epilogue creates a continuation
                            // FlowTask at ContinuationIndex+1. For the leaf-
                            // write site (where TaskIndex == det_agg's group)
                            // that's just TaskIndex+1. From the filter handler
                            // (which may be in an earlier group), we have to
                            // resolve det_agg's actual group via
                            // GetGroupContainingHolder<det_agg_idx>::value;
                            // ContinuationIndex = that + 1.
                            constexpr size_t det_agg_group_filter =
                                std::remove_reference_t<TaskPathType>::template GetGroupContainingHolder<agg_idx_filter>::value;
                            constexpr size_t continuation_idx_filter = det_agg_group_filter + 1;

                            if constexpr (agg_needs_subtree_filter) {
                                // ── Phase 3 cleanup ──
                                // Mirror the leaf-write site: stride-2
                                // when chain may use ctx.subtask; stride-1
                                // otherwise (pure nested FOR_EACH).
                                using EE = agg_element_filter;
                                auto* node = static_cast<AggNode<EE>*>(ctx.current_task->det_aggregate_view);
                                AggChain<EE>* chain = nullptr;
                                if constexpr (agg_needs_stride2_filter) {
                                    chain = static_cast<AggChain<EE>*>(ctx.det_subtask_chain);
                                }
                                if (node != nullptr) {
                                    constexpr uint32_t spc = agg_needs_stride2_filter ? 2u : 1u;
                                    const uint32_t dec = (chain == nullptr) ? spc : 1u;
                                    bool node_done = false;
                                    uint32_t prev_node = atomicSub(&node->pending, dec);
                                    node_done = (prev_node == dec);

                                    if constexpr (agg_needs_stride2_filter) {
                                        if (chain != nullptr) {
                                            uint32_t prev_chain = atomicSub(&chain->pending, 1u);
                                            if (prev_chain == 1u) {
                                                __threadfence();
                                                uint64_t body_slot =
                                                    ctx.current_task->det_view_slot_idx
                                                    + ctx.get_task_id() * spc;
                                                uint64_t chain_total = agg_chain_total<EE>(chain);
                                                chain->total_elements = chain_total;
                                                node->slots()[body_slot + 1u] = AggSlot<EE>{
                                                    chain_total, agg_pack_chain<EE>(chain)
                                                };
                                                __threadfence();
                                                uint32_t prev_sub = atomicSub(&node->pending, 1u);
                                                if (prev_sub == 1u) node_done = true;
                                            }
                                        }
                                    }

                                    if (node_done) {
                                        ctx.current_task->det_aggregate_view = nullptr;
                                        agg_cascade_up<EE, TaskPathType, continuation_idx_filter,
                                                       InitialArgsTuple,
                                                       std::decay_t<decltype(current_args)>,
                                                       std::remove_reference_t<decltype(*ctx.executor)>>(
                                            node, task_path_ptr, ctx.executor, current_args,
                                            this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                            this->parent_reducer_ptr,
                                            ctx.is_first, ctx.round);
                                    }
                                }
                            } else if constexpr (agg_is_vec_filter) {
                                // ── Phase 2 vec cleanup ──
                                using EE = agg_element_filter;
                                using SlotT = LeafContrib<EE>;
                                auto* view = static_cast<DetAggregateView<SlotT>*>(
                                    ctx.current_task->det_aggregate_view);
                                if (view != nullptr) {
                                    uint32_t prev = warp_coalesced_atomic_sub_u32(&view->pending, 1u);
                                    if (prev == 1u) {
                                        using meta_t = DeterministicAggregateMetadata<EE>;
                                        auto* meta = static_cast<meta_t*>(ctx.current_task->reducer_ptr);
                                        ctx.current_task->det_aggregate_view = nullptr;
                                        aggregate_phase2_finalize<EE, TaskPathType, continuation_idx_filter,
                                                                  InitialArgsTuple,
                                                                  std::decay_t<decltype(current_args)>,
                                                                  std::remove_reference_t<decltype(*ctx.executor)>>(
                                            view, meta,
                                            task_path_ptr, ctx.executor, current_args,
                                            this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                            this->parent_reducer_ptr, meta->guaranteed_first,
                                            ctx.round);
                                    }
                                }
                            }
                            // Phase 1 scalar: nothing to do (see comment above).
                        }
                    }

                    using success_type = decltype(execute_chain<Index + 1>(current_args, ctx));
                    return success_type{};
                }
                return execute_chain<Index + 1>(current_args, ctx);
            }
            else if constexpr (holder.operation == operator_type::UNWRAP_PRESENT) {
                // Monadic exit: drop empties, hand the inner value to the
                // next step. The downstream chain's args type changes from
                // M<T> to T, so the success_type is computed against the
                // unwrapped value rather than current_args.
                using args_tuple = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                static_assert(args_tuple::size() == 1,
                    "UNWRAP_PRESENT requires exactly one monadic arg");
                auto unwrap_one = [&](auto& m) {
                    // wrap(*m) -> CudaTuple<T>; make_arg_pack flattens it
                    // into ArgPack<T> for the next chain step.
                    using inner_t = typename ::andes::monad_traits<
                        std::remove_cv_t<std::remove_reference_t<decltype(m)>>>::value_type;
                    using NewPack = ArgPack<inner_t>;
                    using success_type = decltype(execute_chain<Index + 1>(
                        std::declval<NewPack&>(), ctx));
                    if (m.has_value()) {
                        auto new_pack = make_arg_pack(*m);
                        return execute_chain<Index + 1>(new_pack, ctx);
                    } else {
                        ctx.filter_passed = false;
                        ctx.was_skipped = true;
                        return success_type{};
                    }
                };
                return unwrap_one(current_args.template get<0>());
            }
            else if constexpr (holder.operation == operator_type::RECURSE) {
                // Hyperreducer hook: if a DETERMINISTIC_REDUCE sits downstream
                // of this RECURSE and no upstream FOR_EACH has already set
                // det_view_array on this task, allocate a fanout=1 root
                // DetView so the recurse body's value has a slot to land in.
                // (parent=nullptr signals "cascade directly to
                // meta->reducer.accumulator" at the join.)
                using injected_chain_type_r = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                using full_holder_chain_r = typename ConvertTupleToHolderChain<injected_chain_type_r>::type;
                constexpr size_t det_reduce_idx_r =
                    FindDeterministicReduceIndex<full_holder_chain_r, 0, full_holder_chain_r::num_holders>::value;
                constexpr bool has_downstream_det_reduce_r = det_reduce_idx_r < full_holder_chain_r::num_holders;

                if constexpr (has_downstream_det_reduce_r) {
                    using det_reduce_holder_type_r = typename full_holder_chain_r::template holder_at<det_reduce_idx_r>;
                    using det_reducer_type_r = std::decay_t<decltype(det_reduce_holder_type_r::lambda)>;
                    using det_value_type_r = typename det_reducer_type_r::value_type;
                    if (ctx.current_task->det_view_array == nullptr && ctx.get_block_rank() == 0) {
                        auto* root = DetView<det_value_type_r>::allocate(
                            /*fanout=*/1u,
                            /*parent=*/nullptr,
                            /*parent_slot=*/nullptr,
                            /*parent_pending=*/nullptr,
                            det_reducer_type_r::default_value());
                        andes_assert(root != nullptr,
                                     "RECURSE/deterministic_reduce: failed to allocate root DetView\n");
                        ctx.current_task->det_view_array   = static_cast<void*>(root);
                        ctx.current_task->det_view_slot_idx = 0;
                        __threadfence();
                    }
                }

                // Lift ctx into the recurse-flavoured context type so the
                // user's functor body sees `ctx.subtask(...)`. Operators
                // OUTSIDE recurse (transform/filter/etc.) see the bare
                // TaskPathContext which has no subtask method — a misplaced
                // ctx.subtask call is therefore a compile-time error.
                //
                // Per-body reset: each invocation starts with subtask_count=0
                // and a fresh (lazy) chain. The values inherited from the
                // parent task describe a DIFFERENT body's chain.
                ctx.det_subtask_count = 0;
                ctx.det_subtask_chain = nullptr;

                // For the standalone-test DummyContext path (no real
                // TaskPath), just call apply_holder with the dummy ctx
                // directly — DummyContext already exposes no-op subtask
                // overloads for the trace.

                // Monadic skip detection: empty Maybe → no recurse call, no
                // recursive subtask, no chain continuation. The lambda's
                // return type for the present case drives the deduced
                // return; empty short-circuits to a default of that type.
                using args_tuple_for_recurse = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_recurse =
                    args_tuple_for_recurse::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<args_tuple_for_recurse>;

                if constexpr (monadic_recurse) {
                    auto const& maybe_first = current_args.template get<0>();
                    if (!maybe_first.has_value()) {
                        ctx.filter_passed = false;
                        ctx.was_skipped = true;
                        using inner_t = typename ::andes::monad_traits<
                            std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                        using unwrapped_pack_t = ArgPack<inner_t>;
                        using ret_t = decltype(execute_chain<Index + 1>(
                            std::declval<unwrapped_pack_t&>(), ctx));
                        return ret_t{};
                    }
                }

                using CtxT = std::decay_t<decltype(ctx)>;
                auto invoke = [&]() {
                    if constexpr (std::is_same_v<CtxT, DummyContext>) {
                        return apply_holder(holder, current_args, ctx);
                    } else {
                        using TPCleanT = std::remove_reference_t<TaskPathType>;
                        using FlowTaskCleanT = std::remove_reference_t<decltype(*this)>;
                        using SelfT = typename ::andes::recurse_self_of<std::decay_t<decltype(holder)>>::type;
                        typename TPCleanT::template RecurseContext<FlowTaskCleanT, SelfT> rctx = [&] {
                            if constexpr (std::is_void_v<SelfT>) return typename TPCleanT::template RecurseContext<FlowTaskCleanT, SelfT>{ctx};
                            else return typename TPCleanT::template RecurseContext<FlowTaskCleanT, SelfT>{ctx, &holder.lambda};
                        }();
                        // Lever B: seed the saturation width from the recurse
                        // holder's compile-time value at the first (top-level)
                        // invocation; ctx.subtask propagates it to every child.
                        rctx.recurse_saturate = std::decay_t<decltype(holder)>::saturate;
                        // 0xFFFFFFFF = .saturate() auto knee; else manual .saturate<W>
                        // -> live frontier; 0 = off.
                        if (rctx.recurse_saturate == 0xFFFFFFFFu)
                            rctx.auto_saturated = (rctx.executor->auto_saturated != 0);
                        else if (rctx.recurse_saturate != 0)
                            rctx.recurse_frontier = rctx.executor->get_n_live_tasks(rctx.round, 0);
                        using _RRI_disp = typename std::decay_t<decltype(rctx)>::_RRI;
                        if constexpr (_RRI_disp::has_reduce) {
                            bool _may_fold = (rctx.recurse_saturate == 0xFFFFFFFFu) ? rctx.auto_saturated
                                                                                   : (rctx.recurse_saturate != 0);
                            if (_may_fold)
                                rctx._fold_acc = andes::fold_identity<typename _RRI_disp::R, typename _RRI_disp::E>();
                        }
                        // Stopped flow (stop_token): skip the body as if it
                        // called ctx.kill_task() -- no children, no continuation.
                        if (stop_detail::is_stopped(rctx.task_path->stop_)) {
                            if (rctx.get_block_rank() == 0) stop_detail::note_skipped(rctx.task_path->stop_, 1ull);
                            using RecurseRet = decltype(apply_holder(holder, current_args, rctx));
                            rctx.filter_passed = false;
                            static_cast<typename TPCleanT::template TaskPathContext<FlowTaskCleanT>&>(ctx) =
                                static_cast<typename TPCleanT::template TaskPathContext<FlowTaskCleanT>&>(rctx);
                            return RecurseRet{};
                        }
                        auto r = apply_holder(holder, current_args, rctx);
                        // A node that folded carries its subtree value; fold it
                        // in and force the contribution (override kill_task).
                        if constexpr (_RRI_disp::has_reduce) {
                            if (rctx._did_fold) {
                                r = rctx.filter_passed   // a killed node contributes only its folded children
                                  ? andes::fold_into_result<typename _RRI_disp::R>(r, rctx._fold_acc)
                                  : andes::fold_acc_as_result<typename _RRI_disp::R>(r, rctx._fold_acc);
                                rctx.filter_passed = true;
                            }
                        }
                        // Sync base-class state (filter_passed, was_skipped, …)
                        // back onto ctx. RecurseContext adds no new data
                        // members, so the slice-assign is a flat copy of all
                        // TaskPathContext fields (incl. det_subtask_count
                        // and det_subtask_chain that the body populated).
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

                // Monadic-aware: parent may deliver a single Maybe-arg. Empty
                // → skip wave entirely (submit continuation with default-init
                // unwrapped pack so downstream chain types stay consistent).
                // Present → unwrap to T and launch the wave kernel with that
                // ArgPack<T>; the user lambda is called with raw T.
                using parent_args_tuple = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                constexpr bool monadic_wave_v =
                    parent_args_tuple::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple>;

                if constexpr (monadic_wave_v) {
                    auto const& maybe_first = current_args.template get<0>();
                    using inner_t = typename ::andes::monad_traits<
                        std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                    using unwrapped_pack_t = ArgPack<inner_t>;

                    if (!maybe_first.has_value()) {
                        unwrapped_pack_t empty_pack{};
                        if constexpr (has_valid_executor<TaskPathType>::value) {
                            if (ctx.get_task_id() == 0 && ctx.block_id == 0) {
                                if constexpr (TaskIndex + 1 < TaskPathType::task_count) {
                                    auto* skip_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                                        empty_pack,
                                        this->reducer_ptr,
                                        this->future_ptr,
                                        this->carry_ptr,
                                        this->parent_reducer_ptr,
                                        ctx.is_first
                                    );
                                    andes_assert(skip_task != nullptr, "global_malloc returned nullptr for WAVE monadic-empty skip task\n");
                                    ctx.executor->submit(skip_task, ctx.round);
                                } else if (this->future_ptr != nullptr) {
                                    ctx.was_skipped = true;
                                }
                            }
                        }
                        ctx.filter_passed = false;
                        return empty_pack;
                    }

                    // Present → unwrap and launch wave on the inner value.
                    unwrapped_pack_t unwrapped_pack = make_arg_pack(*maybe_first);
                    if constexpr (has_valid_executor<TaskPathType>::value) {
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
                                unwrapped_pack,
                                this->reducer_ptr,
                                this->future_ptr,
                                this->carry_ptr,
                                this->parent_reducer_ptr,
                                wave_launch_smem<TP>(ctx.executor->smem_bytes), ctx.round);
                        }
                    }
                    ctx.filter_passed = false;
                    return unwrapped_pack;
                } else {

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
                            wave_launch_smem<TP>(ctx.executor->smem_bytes), ctx.round);
                    }
                }

                ctx.filter_passed = false;
                return current_args;
                }  // end else (non-monadic)
            }
            else if constexpr (holder.operation == operator_type::FRONTIER) {
                // FRONTIER: double-buffered self-relaunching kernel chain.
                // Must be the last operation in its fused group.
                static_assert(Index + 1 >= num_holders,
                             "FRONTIER must be the last operation in a fused group");

                // Monadic-aware: mirrors WAVE — empty parent Maybe short-circuits
                // the frontier kernel and submits the continuation directly with
                // an empty unwrapped pack; present unwraps T and launches.
                using parent_args_tuple_f = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                constexpr bool monadic_frontier_v =
                    parent_args_tuple_f::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple_f>;

                if constexpr (monadic_frontier_v) {
                    auto const& maybe_first = current_args.template get<0>();
                    using inner_t = typename ::andes::monad_traits<
                        std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                    using unwrapped_pack_t = ArgPack<inner_t>;

                    if (!maybe_first.has_value()) {
                        unwrapped_pack_t empty_pack{};
                        if constexpr (has_valid_executor<TaskPathType>::value) {
                            if (ctx.get_task_id() == 0 && ctx.block_id == 0) {
                                if constexpr (TaskIndex + 1 < TaskPathType::task_count) {
                                    auto* skip_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                                        empty_pack,
                                        this->reducer_ptr,
                                        this->future_ptr,
                                        this->carry_ptr,
                                        this->parent_reducer_ptr,
                                        ctx.is_first
                                    );
                                    andes_assert(skip_task != nullptr, "global_malloc returned nullptr for FRONTIER monadic-empty skip task\n");
                                    ctx.executor->submit(skip_task, ctx.round);
                                } else if (this->future_ptr != nullptr) {
                                    ctx.was_skipped = true;
                                }
                            }
                        }
                        ctx.filter_passed = false;
                        return empty_pack;
                    }

                    unwrapped_pack_t unwrapped_pack = make_arg_pack(*maybe_first);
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
                                            HolderT_frontier::saturate,
                                            HolderT_frontier::grain,
                                            TP, ET>(
                                holder.lambda,
                                holder.capacity_func,
                                task_path_ptr,
                                ctx.executor,
                                unwrapped_pack,
                                this->reducer_ptr,
                                this->future_ptr,
                                this->carry_ptr,
                                this->parent_reducer_ptr,
                                wave_launch_smem<TP>(ctx.executor->smem_bytes), ctx.round);
                        }
                    }
                    ctx.filter_passed = false;
                    return unwrapped_pack;
                } else {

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
                                        HolderT_frontier::saturate,
                                        HolderT_frontier::grain,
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
                            wave_launch_smem<TP>(ctx.executor->smem_bytes), ctx.round);
                    }
                }

                ctx.filter_passed = false;
                return current_args;
                }  // end else (non-monadic)
            }
            else if constexpr (holder.operation == operator_type::SUBFLOW) {
                // SUBFLOW: Like REDUCE/AGGREGATE, this breaks fusion and spawns a task
                // Must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "SUBFLOW must be the last operation in a fused group");

                // Monadic subflow dispatch: parent chain delivers a single
                // Maybe-arg → inner runs against the unwrapped value type
                // (fresh, per design doc). Empty input short-circuits the
                // entire subflow — no future allocation, no task creation.
                using parent_args_tuple = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                constexpr bool monadic_subflow_v =
                    ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple>
                    && parent_args_tuple::size() == 1;

                if constexpr (monadic_subflow_v) {
                    auto const& maybe_first = current_args.template get<0>();
                    if (!maybe_first.has_value()) {
                        // Skip entire subflow: no future, no inner task, no
                        // continuation. Mark the parent task as "skipped" so
                        // the existing filter-drops-all machinery handles
                        // result propagation (future stays unset and the
                        // framework's finalize_all() flips it to skipped).
                        ctx.filter_passed = false;
                        ctx.was_skipped = true;
                        // Need a value-stable return so this branch and the
                        // present branch agree on type. The existing path
                        // returns a default-constructed subflow_result_type.
                        using inner_t = typename ::andes::monad_traits<
                            std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                        using monadic_args_tuple = CudaTuple<inner_t>;
                        using skipped_result_t = typename ExtractArgsForSubflow<monadic_args_tuple>::template apply<std::decay_t<decltype(holder)>, decltype(ctx)>;
                        return make_default_for_type_deduction<skipped_result_t>();
                    }
                }

                auto* subflow_taskpath = holder.device_taskpath;

                // Set executor on subflow TaskPath; it inherits this flow's stop scope.
                subflow_taskpath->set_executor(ctx.executor, ctx.round);
                subflow_taskpath->inherit_stop(stop_detail::task_path_stop(task_path_ptr));

                // Compute the subflow's result type
                using args_tuple_type = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                using subflow_result_type = typename ExtractArgsForSubflow<args_tuple_type>::template apply<std::decay_t<decltype(holder)>, decltype(ctx)>;
                
                // Allocate DeviceFuture for subflow result
                using FutureType = typename TupleToDeviceFuture<subflow_result_type>::type;
                using FutureValueType = typename std::remove_pointer<FutureType>::type;
                auto* subflow_future = allocate_flow_future<FutureValueType>();
                andes_assert(subflow_future != nullptr, "global_malloc returned nullptr for SUBFLOW DeviceFuture (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");

                // Create the first task with current args and the future.
                // For monadic-subflow-present, unwrap the Maybe so the inner
                // flow sees the raw value type.
                auto subflow_task = [&]() {
                    if constexpr (monadic_subflow_v) {
                        auto const& m = current_args.template get<0>();
                        auto unwrapped_pack = make_arg_pack(*m);
                        using ArgsTuple = typename std::decay_t<decltype(unwrapped_pack)>::as_tuple_type;
                        return subflow_taskpath->template createNextTask<0, ArgsTuple>(
                            unwrapped_pack,
                            DIMS<1>(1),
                            nullptr,
                            subflow_future,
                            nullptr,
                            ctx.current_task->reducer_ptr,
                            true);
                    } else {
                        using ArgsTuple = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                        return subflow_taskpath->template createNextTask<0, ArgsTuple>(
                            current_args,
                            DIMS<1>(1),
                            nullptr,
                            subflow_future,
                            nullptr,
                            ctx.current_task->reducer_ptr,
                            true);
                    }
                }();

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
                // Single-thread inline (block_id 0 only) — restricted to a
                // block_size==1 first group. A block>1 group needs block_size
                // cooperating threads we don't have here, so enqueue it normally.
                if constexpr (SubflowTP::first_group_inline_safe &&
                              SubflowTP::first_group_block_size == 1) {
                    subflow_task->run(ctx.shared_allocator, ctx.round, 0, 0);
                    andes::global_free(subflow_task);
                } else {
                    ctx.executor->submit(subflow_task, ctx.round);
                }

                // Create continuation task - it will read from the future when it runs
                if constexpr (TaskIndex + 1 < TaskPathType::task_count) {
                    defer_future_continuation(ctx, subflow_future);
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

                // Monadic-aware: parent may deliver a single Maybe-arg. Empty
                // short-circuits the whole step — no future is allocated, no
                // continuation is scheduled, no reducer pending_defers is
                // bumped. The downstream chain's input type is the unwrapped
                // future-content type (same as the present path); the type
                // stability of the auto return comes from
                // make_default_for_type_deduction.
                using parent_args_tuple_ds = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_devsub_v =
                    parent_args_tuple_ds::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple_ds>;

                if constexpr (monadic_devsub_v) {
                    auto const& maybe_first = current_args.template get<0>();
                    using inner_t = typename ::andes::monad_traits<
                        std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                    using future_ptr_type = decltype(holder.lambda(ctx, std::declval<inner_t>()));

                    if (!maybe_first.has_value()) {
                        ctx.filter_passed = false;
                        ctx.was_skipped = true;
                        return make_default_for_type_deduction<CudaTuple<future_ptr_type>>();
                    }

                    future_ptr_type device_future = holder.lambda(ctx, *maybe_first);
                    device_future->flow_managed = true;

                    if (ctx.current_task->reducer_ptr != nullptr) {
                        atomicAdd(&ctx.current_task->reducer_ptr->pending_defers, 1);
                        device_future->parent_reducer = ctx.current_task->reducer_ptr;
                    }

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
                        andes_assert(continuation_task != nullptr, "global_malloc returned nullptr for DEVICE_SUBFLOW monadic continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(continuation_task);
                    } else {
                        if (this->future_ptr != nullptr) {
                            device_future->chained_future = this->future_ptr;
                        }
                        if (this->parent_reducer_ptr != nullptr) {
                            atomicSub(&this->parent_reducer_ptr->pending_defers, 1);
                        }
                    }

                    ctx.filter_passed = false;
                    return make_default_for_type_deduction<CudaTuple<future_ptr_type>>();
                } else {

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
                    defer_future_continuation(ctx, device_future);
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
                }  // end else (non-monadic)
            }
            else if constexpr (holder.operation == operator_type::WHILE_CONDITION) {
                // WHILE_CONDITION: Evaluate condition and decide whether to continue loop.
                // WHILE_BODY is the next task.
                //
                // Monadic-aware: at iter 1 the parent chain may deliver a single
                // Maybe-arg. Empty → exit loop (no body, jump to after); present
                // → unwrap, call user condition with T, and forward the
                // unwrapped args. Iter 2+ runs on T naturally because the
                // body returns T (fresh subflow) and the future carries T.
                using parent_args_tuple = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_while_cond =
                    parent_args_tuple::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple>;

                if constexpr (monadic_while_cond) {
                    auto const& maybe_first = current_args.template get<0>();
                    using inner_t = typename ::andes::monad_traits<
                        std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                    using unwrapped_pack_t = ArgPack<inner_t>;

                    if (!maybe_first.has_value()) {
                        // Empty → exit loop. Jump to the task after WHILE_BODY
                        // (TaskIndex + 2), forwarding default-init unwrapped args
                        // to match the chain's post-loop type.
                        unwrapped_pack_t empty_pack{};
                        if constexpr (TaskIndex + 2 < TaskPathType::task_count) {
                            auto* skip_task = task_path_ptr->template createNextTask<TaskIndex + 2, InitialArgsTuple>(
                                empty_pack,
                                this->reducer_ptr,
                                this->future_ptr,
                                this->carry_ptr,
                                this->parent_reducer_ptr,
                                ctx.is_first
                            );
                            andes_assert(skip_task != nullptr, "global_malloc returned nullptr for WHILE_CONDITION monadic-empty skip task\n");
                            ctx.executor->submit(skip_task, ctx.round);
                        } else if (this->future_ptr != nullptr) {
                            // Loop is last in chain. Mark future as skipped via
                            // the same path filter-drops-all uses.
                            ctx.was_skipped = true;
                        }
                        ctx.filter_passed = false;
                        return empty_pack;
                    }

                    // Present case: build unwrapped pack and call user cond.
                    unwrapped_pack_t unwrapped_pack = make_arg_pack(*maybe_first);
                    bool continue_loop = unwrapped_pack.apply_with_context(holder.condition, ctx);
                    if (continue_loop) {
                        ctx.filter_passed = true;
                        return unwrapped_pack;
                    } else {
                        if constexpr (TaskIndex + 2 < TaskPathType::task_count) {
                            auto* skip_task = task_path_ptr->template createNextTask<TaskIndex + 2, InitialArgsTuple>(
                                unwrapped_pack,
                                this->reducer_ptr,
                                this->future_ptr,
                                this->carry_ptr,
                                this->parent_reducer_ptr,
                                ctx.is_first
                            );
                            andes_assert(skip_task != nullptr, "global_malloc returned nullptr for WHILE_CONDITION monadic-false skip task\n");
                            ctx.executor->submit(skip_task, ctx.round);
                        } else if (this->future_ptr != nullptr) {
                            auto unwrapped_result = unwrapped_pack.unwrap_all();
                            using ResultTuple = decltype(unwrapped_result);
                            using FutureType = typename TupleToDeviceFuture<ResultTuple>::type;
                            auto* future = reinterpret_cast<typename std::remove_pointer<FutureType>::type*>(this->future_ptr);
                            future->set(unwrapped_result);
                        }
                        ctx.filter_passed = false;
                        return unwrapped_pack;
                    }
                } else {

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
                        // The loop just exited — its successor (typically a
                        // det_reduce/det_aggregate or further chain) inherits
                        // this task's hyperreducer slot.
                        skip_task->det_view_array     = ctx.current_task->det_view_array;
                        skip_task->det_aggregate_view = ctx.current_task->det_aggregate_view;
                        skip_task->det_view_slot_idx  = ctx.current_task->det_view_slot_idx + ctx.get_task_id() * SLOTS_PER_CHILD;
                        skip_task->det_subtask_count  = ctx.det_subtask_count;
                        skip_task->det_subtask_chain  = ctx.det_subtask_chain;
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
                }  // end else (non-monadic)
            }
            else if constexpr (holder.operation == operator_type::WHILE_BODY) {
                // WHILE_BODY: Execute the subflow, then re-enqueue the condition
                // WHILE_CONDITION is the previous task (TaskIndex - 1)
                static_assert(TaskIndex > 0, "WHILE_BODY must come after WHILE_CONDITION (TaskIndex > 0)");
                
                auto* subflow_taskpath = holder.device_taskpath;
                subflow_taskpath->set_executor(ctx.executor, ctx.round);
                subflow_taskpath->inherit_stop(stop_detail::task_path_stop(task_path_ptr));   // inherit this flow's stop scope
                
                // Compute the subflow's result type - use ExtractArgsForWhileBody to unwrap futures
                using args_tuple_type = typename std::decay_t<decltype(current_args)>::as_tuple_type;
                using subflow_result_type = typename ExtractArgsForWhileBody<args_tuple_type>::template apply<std::decay_t<decltype(holder)>, decltype(ctx)>;
                
                // Allocate DeviceFuture for subflow result
                using FutureType = typename TupleToDeviceFuture<subflow_result_type>::type;
                using FutureValueType = typename std::remove_pointer<FutureType>::type;
                auto* subflow_future = allocate_flow_future<FutureValueType>();
                andes_assert(subflow_future != nullptr, "global_malloc returned nullptr for WHILE_BODY DeviceFuture (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");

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
                // Single-thread inline (block_id 0 only) — restricted to a
                // block_size==1 first group; a block>1 body enqueues normally.
                if constexpr (WhileBodyTP::first_group_inline_safe &&
                              WhileBodyTP::first_group_block_size == 1) {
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

                // Carry hyperreducer state across loop iterations so the
                // eventual loop-exit (WHILE_CONDITION skip branch) hands the
                // det_view / det_aggregate_view to the downstream operator.
                condition_task->det_view_array     = ctx.current_task->det_view_array;
                condition_task->det_aggregate_view = ctx.current_task->det_aggregate_view;
                condition_task->det_view_slot_idx  = ctx.current_task->det_view_slot_idx + ctx.get_task_id() * SLOTS_PER_CHILD;
                condition_task->det_subtask_count  = ctx.det_subtask_count;
                condition_task->det_subtask_chain  = ctx.det_subtask_chain;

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

                // Hyperreducer hook: if the downstream reducer is deterministic, allocate
                // a per-spawn DetView<T> for this FOR_EACH's children. Each child
                // inherits det_view_array=this_view, det_view_slot_idx=2*logical_tid
                // (slot 2k is body, slot 2k+1 is subtree fold). When no subtasks are
                // spawned in this segment, the subtree slot stays at identity; the
                // DETERMINISTIC_REDUCE op decrements pending by 2 to claim both
                // slots in one shot. parent_slot/parent_pending are inherited from
                // the current task: the FOR_EACH-task itself sits in some parent
                // view (or, at the top level, the root view allocated by BUILD_METADATA).
                using injected_chain_type = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                using full_holder_chain = typename ConvertTupleToHolderChain<injected_chain_type>::type;
                constexpr size_t det_reduce_idx =
                    FindDeterministicReduceIndex<full_holder_chain, 0, full_holder_chain::num_holders>::value;
                constexpr bool has_downstream_det_reduce = det_reduce_idx < full_holder_chain::num_holders;
                constexpr size_t det_agg_idx =
                    FindDeterministicAggregateIndex<full_holder_chain, 0, full_holder_chain::num_holders>::value;
                constexpr bool has_downstream_det_aggregate = det_agg_idx < full_holder_chain::num_holders;
                static_assert(!(has_downstream_det_reduce && has_downstream_det_aggregate),
                              "FOR_EACH cannot currently feed both DETERMINISTIC_REDUCE and "
                              "DETERMINISTIC_AGGREGATE downstream in the same chain.");

                if (total_size != 0){
                    void* spawned_view_ptr = nullptr;
                    // Phase 3 stride-2 spawn coalesces the AggNode + the
                    // child FlowTask into one global_malloc. When that
                    // happens, this is the address inside the AggNode block
                    // where the FlowTask is placement-new'd (else nullptr,
                    // meaning createNextTask should allocate fresh).
                    void* embedded_next_task_mem = nullptr;
                    if constexpr (has_downstream_det_reduce) {
                        using det_reduce_holder_type = typename full_holder_chain::template holder_at<det_reduce_idx>;
                        using det_reducer_type = std::decay_t<decltype(det_reduce_holder_type::lambda)>;
                        using det_value_type = typename det_reducer_type::value_type;

                        // Compile-time check: if every holder between this
                        // FOR_EACH and the DETERMINISTIC_REDUCE is simple (no
                        // RECURSE / nested FOR_EACH / SUBFLOW / WHILE_LOOP),
                        // none of the children can ever write a subtree slot.
                        // Allocate the view with slots_per_child=1.
                        constexpr bool simple_segment =
                            SegmentIsSubtreeFree<full_holder_chain,
                                                 Index + 1, det_reduce_idx>::value;
                        constexpr uint32_t this_slots_per_child = simple_segment ? 1u : 2u;

                        // Resolve where THIS FOR_EACH-task's spawning thread writes:
                        // its body slot is at (slot_idx + my_tid*SLOTS_PER_CHILD) in
                        // the parent view (if any). The grandchildren's fold cascades
                        // into the first subtree slot at (base + 1).
                        auto* cur_view = static_cast<DetView<det_value_type>*>(ctx.current_task->det_view_array);
                        det_value_type* parent_slot   = nullptr;
                        uint32_t*       parent_pending = nullptr;
                        if (cur_view != nullptr) {
                            // cur_view is a nested-spawn parent — it must have
                            // slots_per_child=2 since its segment contains this
                            // FOR_EACH (not simple). The constant 2 here matches
                            // cur_view->slots_per_child by construction.
                            uint64_t base = ctx.current_task->det_view_slot_idx + ctx.get_task_id() * SLOTS_PER_CHILD;
                            parent_slot   = &cur_view->slots()[base + 1];
                            parent_pending = &cur_view->pending;
                            // FOR_EACH-spawning thread has no body and uses exactly
                            // one subtree slot (the one its grandchildren will
                            // cascade into). Claim body + (MAX-1) unused subtree
                            // slots in one atomicSub. The 1 used subtree slot is
                            // claimed when the sub-DetView fold lands there.
                            atomicSub(parent_pending, SLOTS_PER_CHILD - 1u);
                        }

                        auto* new_view = DetView<det_value_type>::allocate(
                            total_size, cur_view, parent_slot, parent_pending,
                            det_reducer_type::default_value(),
                            /*parent_chain=*/nullptr,
                            /*slots_per_child=*/this_slots_per_child);
                        andes_assert(new_view != nullptr,
                                     "FOR_EACH/deterministic_reduce: DetView allocation failed (fanout=", total_size, ")\n");
                        spawned_view_ptr = static_cast<void*>(new_view);
                        __threadfence();
                    }

                    void* spawned_agg_view_ptr = nullptr;
                    if constexpr (has_downstream_det_aggregate) {
                        // Phase 3 gate: chain may contain simple ops, RECURSE,
                        // nested FOR_EACH, SUBFLOW/DEVICE_SUBFLOW, or
                        // WHILE_LOOP. AGGREGATE / WAVE / FRONTIER / CLOSE
                        // would terminate the segment and are rejected here.
                        static_assert(
                            AggregateSegmentAllowed<full_holder_chain,
                                                    Index + 1, det_agg_idx>::value,
                            "deterministic_aggregate does not support the "
                            "given segment between FOR_EACH and "
                            "DETERMINISTIC_AGGREGATE — only simple ops, "
                            "RECURSE, nested FOR_EACH, SUBFLOW/DEVICE_SUBFLOW, "
                            "and WHILE_LOOP are permitted.");

                        // `agg_needs_subtree` selects the Phase 3 cascade
                        // codepath (any non-simple op or nested FOR_EACH in
                        // the prefix). `agg_needs_stride2` is tighter — it
                        // only forces the stride-2 (body+subtree) slot
                        // layout when the chain may actually write both
                        // slots for the same child (RECURSE / SUBFLOW /
                        // WHILE_LOOP). Pure nested FOR_EACH stays on Phase
                        // 3 cascade but uses stride-1 to halve the per-node
                        // slot allocation.
                        constexpr bool agg_needs_subtree =
                            AggregateNeedsSubtreeSlots<full_holder_chain, det_agg_idx>::value;
                        constexpr bool agg_needs_stride2 =
                            AggregateNeedsStride2<full_holder_chain, det_agg_idx>::value;
                        constexpr uint32_t agg_slots_per_child =
                            agg_needs_stride2 ? 2u : 1u;


                        // Deduce the lambda's raw return type and project to
                        // (element type T, slot storage type). Stride-1 with
                        // scalar lambda return keeps slot type == T (Phase 1
                        // fast path); stride-1 with LocalVector<T>* return
                        // uses LeafContrib<T> (Phase 2); stride-2 always
                        // uses LeafContrib<T> so subtree slots can hold
                        // concatenated sub-view contributions.
                        //
                        // det_agg_idx is the index in the INJECTED chain
                        // (full_holder_chain) — so both the type-pair lookup
                        // and the holder lookup must use the injected chain
                        // too. Using flow_type_pairs / flow_chain_type here
                        // (un-injected) would silently misalign indices when
                        // metadata holders are inserted before the det_agg,
                        // yielding a wrong lambda return type at the spawn
                        // site while the finalize site (which uses runtime
                        // decltype) still sees the right one.
                        using injected_type_pairs =
                            typename DetermineOriginalArguments<full_holder_chain, DummyContext, 0, InitialArgsTuple>::type;
                        using det_agg_input_args =
                            typename GetInputTypesAt<injected_type_pairs, det_agg_idx>::type;
                        using det_agg_holder_type =
                            typename full_holder_chain::template holder_at<det_agg_idx>;
                        using det_agg_lambda_return =
                            typename ApplyArgsToHolderWithContext<det_agg_holder_type, DummyContext, det_agg_input_args>::type;
                        using det_agg_element_type =
                            typename det_agg_element_of<det_agg_lambda_return>::type;
                        constexpr bool det_agg_is_vec = is_local_vector_ptr<det_agg_lambda_return>::value;
                        using det_agg_slot_type = std::conditional_t<
                            det_agg_is_vec || agg_needs_subtree,
                            LeafContrib<det_agg_element_type>,
                            det_agg_element_type>;

                        if constexpr (agg_needs_subtree) {
                            // Phase 3 path — new AggNode/AggOp structures
                            // (see agg_phase3.cuh).
                            using NodeT = AggNode<det_agg_element_type>;
                            using OpT   = AggOp<det_agg_element_type>;
                            using SlotT = AggSlot<det_agg_element_type>;

                            auto* parent_node = static_cast<NodeT*>(
                                ctx.current_task->det_aggregate_view);
                            SlotT*    agg_parent_slot   = nullptr;
                            uint32_t* agg_parent_pending = nullptr;
                            OpT*      op_ctx     = nullptr;
                            uint32_t  new_depth  = 0u;

                            if (parent_node != nullptr) {
                                // Nested FOR_EACH spawn — sub-AggNode
                                // cascades into the parent's slot for this
                                // logical_tid. With stride-2 that's the
                                // subtree slot at (base + 1); with stride-1
                                // it's the single slot at `base`. The
                                // body-slot pre-claim only applies to
                                // stride-2 (it claims the unused body slot
                                // because the FOR_EACH-spawning thread has
                                // no value to write).
                                op_ctx    = parent_node->op;
                                new_depth = parent_node->depth + 1u;
                                uint64_t base = ctx.current_task->det_view_slot_idx
                                              + ctx.get_task_id() * agg_slots_per_child;
                                if constexpr (agg_needs_stride2) {
                                    agg_parent_slot    = &parent_node->slots()[base + 1u];
                                    agg_parent_pending = &parent_node->pending;
                                    atomicSub(agg_parent_pending, agg_slots_per_child - 1u);
                                } else {
                                    agg_parent_slot    = &parent_node->slots()[base];
                                    agg_parent_pending = &parent_node->pending;
                                }
                            } else {
                                // Root spawn — allocate the AggOp this whole
                                // operation's cascade will share.
                                using meta_t = DeterministicAggregateMetadata<det_agg_element_type>;
                                auto* meta_at_spawn = reinterpret_cast<meta_t*>(
                                    ctx.current_task->reducer_ptr);
                                void* op_mem = andes::global_malloc(sizeof(OpT));
                                andes_assert(op_mem != nullptr,
                                             "FOR_EACH/det_agg: AggOp alloc failed\n");
                                op_ctx = static_cast<OpT*>(op_mem);
                                agg_op_init<det_agg_element_type>(
                                    op_ctx, static_cast<void*>(meta_at_spawn));
#ifdef ANDES_PHASE3_TIMING
                                {
                                    unsigned long long _t;
                                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t));
                                    printf("PHASE3_TIMING WRITE_START clock=%llu\n", _t);
                                }
#endif
                            }

                            // Slot count per AggNode = total_size *
                            // agg_slots_per_child (1 for pure nested FOR_EACH,
                            // 2 for chains that may use ctx.subtask /
                            // sub-flow / while_loop and thus write both body
                            // and subtree on the same logical_tid).
                            const uint32_t node_fanout =
                                static_cast<uint32_t>(total_size) * agg_slots_per_child;
                            // Coalesce the child FlowTask into the AggNode
                            // allocation. Round 2 of a 3-level Phase 3
                            // dispatch (e.g. Billion) otherwise fires 2M+
                            // gallatin allocs back-to-back; combining the
                            // AggNode and its corresponding FlowTask halves
                            // that. The task lives in the tail of the
                            // AggNode block and is reclaimed when the
                            // AggNode is freed at cascade-up.
                            constexpr size_t embedded_task_sz =
                                std::remove_reference_t<TaskPathType>::template next_task_size_for<TaskIndex + 1, InitialArgsTuple>(current_args, dims);
                            auto* new_node = agg_node_alloc<det_agg_element_type>(
                                op_ctx, parent_node, agg_parent_slot,
                                agg_parent_pending, /*parent_chain=*/nullptr,
                                node_fanout, new_depth,
                                /*extra_bytes=*/embedded_task_sz);
                            // Phase 3 allocates ~32 KB AggNodes by the
                            // million at Billion scale; under gallatin
                            // pressure this is the most likely failure
                            // mode. Build with -DANDES_DEBUG=ON to surface
                            // the failure as a clear panic with depth /
                            // fanout / bytes; in Release the assert is
                            // compiled out and the next line silently
                            // dereferences nullptr (illegal memory access).
                            andes_assert(new_node != nullptr,
                                "agg_node_alloc returned nullptr (depth=",
                                new_depth, ", fanout=", node_fanout,
                                ", embedded_task_sz=", embedded_task_sz,
                                ", bytes~=",
                                (sizeof(AggNode<det_agg_element_type>)
                                 + static_cast<uint64_t>(node_fanout) * sizeof(AggSlot<det_agg_element_type>)
                                 + embedded_task_sz),
                                ")\n");
                            agg_node_register<det_agg_element_type>(op_ctx, new_node);
                            spawned_agg_view_ptr = static_cast<void*>(new_node);
                            embedded_next_task_mem = agg_node_extra_region<det_agg_element_type>(new_node);
                            __threadfence();
                        } else {
                            // Phase 1/2 path — existing DetAggregateView code.
                            auto* cur_view_agg = static_cast<DetAggregateView<det_agg_slot_type>*>(
                                ctx.current_task->det_aggregate_view);
                            det_agg_slot_type* agg_parent_slot   = nullptr;
                            uint32_t*          agg_parent_pending = nullptr;
                            if (cur_view_agg != nullptr) {
                                uint64_t base = ctx.current_task->det_view_slot_idx + ctx.get_task_id() * SLOTS_PER_CHILD;
                                agg_parent_slot    = &cur_view_agg->slots()[base + 1];
                                agg_parent_pending = &cur_view_agg->pending;
                                atomicSub(agg_parent_pending, SLOTS_PER_CHILD - 1u);
                            }
                            // slots_per_child==1 means there's no subtree
                            // slot to leave zero. In that case every leaf
                            // writes its own body slot — Phase 1 scalar
                            // writes the value directly, Phase 2 vec writes
                            // LeafContrib{detach_or_nullptr, count} (empty
                            // vec → {nullptr, 0}, but the slot is still
                            // explicitly assigned). No slot is left to read
                            // from un-init'd memory.
                            //
                            // Skipping the pre-zero loop removes the single-
                            // threaded N-byte memset that dominates the
                            // FOR_EACH spawn site at large fanouts —
                            // FlatBillion's 4 GB view was ~15 s of serial
                            // memset on the lone root-task thread.
                            //
                            // Phase 3 stride-2 still needs zero-init: the
                            // subtree slot adjacent to each body slot is
                            // only written when a cascade lands there, so
                            // empty children must read as count=0.
                            //
                            // FILTER in the segment also re-enables zero-
                            // init: filter-rejected leaves never reach the
                            // det_aggregate leaf write, so their slot stays
                            // unwritten. Phase 1's lock-free finalize blindly
                            // copies all N slots; Phase 2's materialize reads
                            // every LeafContrib's count. Both depend on the
                            // unwritten slot reading as the default/empty
                            // sentinel — which only the pre-zero guarantees.
                            constexpr bool segment_has_filter =
                                SegmentHasFilter<full_holder_chain, Index + 1, det_agg_idx>::value;
                            constexpr bool slots_all_written =
                                (agg_slots_per_child == 1u) && !segment_has_filter;
                            auto* new_agg_view = DetAggregateView<det_agg_slot_type>::allocate(
                                total_size,
                                /*parent=*/cur_view_agg,
                                /*parent_slot=*/agg_parent_slot,
                                /*parent_pending=*/agg_parent_pending,
                                /*slots_per_child=*/agg_slots_per_child,
                                /*parent_chain=*/nullptr,
                                /*skip_zero_init=*/slots_all_written);
                            andes_assert(new_agg_view != nullptr,
                                         "FOR_EACH/deterministic_aggregate: DetAggregateView allocation failed (fanout=", total_size, ")\n");
                            spawned_agg_view_ptr = static_cast<void*>(new_agg_view);
                            __threadfence();

                            // The Phase 1 lock-free finalize is triggered from
                            // inside the leaf handler (by logical_tid 0), not
                            // here at spawn time. submit(task, round) is only
                            // safe for round ∈ {ctx.round, ctx.round + 1} —
                            // beyond that the framework's cleanup pass
                            // (queues[(round + 1) % 3].reset_queue) wipes the
                            // queue before it can be read. The leaf task
                            // runs one round after this FOR_EACH, so its
                            // logical_tid-0 thread is the right place to
                            // submit the finalize for one-round-later.
                            // (See agg_phase1_join.cuh + det_agg leaf handler.)
                        }
                    }

                    // The chain runs on all block_size threads, but the for_each
                    // spawn must happen exactly once per logical task. block_id 0
                    // owns it (mirrors submit_next_task's `if (block_id != 0)
                    // return` guard for transform continuations). dims was already
                    // computed cooperatively above, so block>1 for_each lambdas
                    // still see all their threads.
                    if (ctx.block_id == 0) {
                    bool launched_inline_in_place = false;
#if ANDES_INLINE_SPAWN_LAUNCH
                    // Statically typed-launchable child: build it in place (no heap
                    // object at all) when this spawn gets an inline-launch slot.
                    if constexpr (!has_downstream_det_reduce && !has_downstream_det_aggregate &&
                                  requires { typename std::remove_reference_t<TaskPathType>::template InPlaceTaskType<TaskIndex + 1, InitialArgsTuple, 1>; }) {
                        using child_t = typename InlineChildType<std::remove_reference_t<TaskPathType>, TaskIndex + 1, InitialArgsTuple,
                                                                 std::decay_t<decltype(dims)>, std::decay_t<decltype(current_args)>>::type;
                        if constexpr (child_t::typed_launchable) {
                            constexpr size_t B = (sizeof(child_t) + 63) & ~size_t(63);
                            if (embedded_next_task_mem == nullptr && total_size != 0 &&
                                atomicCAS(&andes_inline_task_busy<B>, 0u, 1u) == 0u) {
                                if (ctx.executor->try_take_inline_launch(ctx.round)) {
                                    GpuTaskBase* child = task_path_ptr->template createNextTaskInPlace<TaskIndex + 1, InitialArgsTuple>(
                                        (void*)andes_inline_task_buf<B>.bytes, current_args, dims,
                                        ctx.current_task->reducer_ptr, ctx.current_task->future_ptr,
                                        ctx.current_task->carry_ptr, ctx.current_task->parent_reducer_ptr, ctx.is_first);
                                    child->n_threads_in_task = total_size;
                                    child->inline_slots_held = 1;   // took an inline-launch budget slot
                                    __threadfence();
                                    using exec_t = std::remove_reference_t<decltype(*ctx.executor)>;
                                    uint32_t bs = child->block_size;
                                    uint32_t tpb = exec_t::ExecutorBlockSize / bs;
                                    if (tpb == 0) tpb = 1;
                                    const uint64_t blocks_needed = (total_size + tpb - 1) / tpb;
                                    child->launch_custom_kernel((void*)ctx.executor, ctx.round, total_size,
                                                                (uint32_t)blocks_needed, ctx.executor->smem_bytes);
                                    { auto* executor = ctx.executor; ANDES_STATS_INC(stats_cdp_launches); (void)executor; }
                                    ANDES_FPROF_COUNT(K_INLINE_LAUNCH);
                                    launched_inline_in_place = true;
                                }
                                __threadfence();
                                atomicExch(&andes_inline_task_busy<B>, 0u);
                            }
                        }
                    }
#endif
                    if (!launched_inline_in_place) {
                    // Create next task with the dims (N_DIMS deduced from dims).
                    // If embedded_next_task_mem != nullptr, the Phase 3 spawn
                    // above carved its task out of the AggNode block — use
                    // placement-new there instead of allocating a separate
                    // FlowTask. is_embedded=true tells clean_tasks_kernel to
                    // skip the per-task global_free.
                    GpuTaskBase* next_task = (embedded_next_task_mem != nullptr)
                        ? task_path_ptr->template createNextTaskInPlace<TaskIndex + 1, InitialArgsTuple>(
                              embedded_next_task_mem, current_args, dims,
                              ctx.current_task->reducer_ptr, ctx.current_task->future_ptr,
                              ctx.current_task->carry_ptr, ctx.current_task->parent_reducer_ptr,
                              ctx.is_first)
                        : task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                              current_args, dims,
                              ctx.current_task->reducer_ptr, ctx.current_task->future_ptr,
                              ctx.current_task->carry_ptr, ctx.current_task->parent_reducer_ptr,
                              ctx.is_first);
                    next_task->n_threads_in_task = total_size;

                    if constexpr (has_downstream_det_reduce) {
                        // Wire the children's shared DetView<T>. The DETERMINISTIC_REDUCE
                        // op computes per-thread slot index from logical_tid, so the
                        // task-level det_view_slot_idx stays 0 (it's only meaningful
                        // for single-thread tasks like a recurse continuation).
                        next_task->det_view_array = spawned_view_ptr;
                        next_task->det_view_slot_idx = 0;
                        next_task->det_subtask_count = 0;
                    }
                    if constexpr (has_downstream_det_aggregate) {
                        // FOR_EACH children compute slot from logical_tid:
                        //   slot = det_view_slot_idx + tid * slots_per_child
                        // For the root FOR_EACH, det_view_slot_idx = 0 so the
                        // children write at tid * spc. Recurse continuations
                        // (set up by RecurseTask) will overwrite slot_idx with
                        // the per-tid offset.
                        next_task->det_aggregate_view = spawned_agg_view_ptr;
                        next_task->det_view_slot_idx = 0;
                        next_task->det_subtask_count = 0;
                        next_task->det_subtask_chain = nullptr;
                    }

                    // Ensure task is fully initialized before submitting
                    __threadfence();

                    andes_assert(ctx.executor != nullptr, "executor is null before submit in for_each! TaskIndex=", TaskIndex, " this=", (void*)this, " task_path_ptr=", (void*)task_path_ptr, "\n");

#if ANDES_INLINE_SPAWN_LAUNCH
                    // A typed child would be dispatched next round by the
                    // controller's one-task path, i.e. launch_custom_kernel with
                    // these exact arguments. Doing it now saves that round. The
                    // kernel copies everything it needs (kargs by value), so the
                    // task object is dead once the launch returns — the controller
                    // path likewise frees it concurrently with the kernel. Only
                    // plain spawns qualify: no det views / embedded storage.
                    bool launched_inline = false;
                    if constexpr (!has_downstream_det_reduce && !has_downstream_det_aggregate) {
                        if (embedded_next_task_mem == nullptr && total_size != 0 &&
                            next_task->fast_reduce && ANDES_TASK_DIRECT_DISPATCH(next_task) &&
                            ctx.executor->try_take_inline_launch(ctx.round)) {
                            next_task->inline_slots_held = 1;   // took an inline-launch budget slot
                            using exec_t = std::remove_reference_t<decltype(*ctx.executor)>;
                            uint32_t bs = next_task->block_size;
                            uint32_t tpb = exec_t::ExecutorBlockSize / bs;
                            if (tpb == 0) tpb = 1;
                            uint64_t blocks_needed = (total_size + tpb - 1) / tpb;
                            next_task->launch_custom_kernel((void*)ctx.executor, ctx.round, total_size,
                                                            (uint32_t)blocks_needed, ctx.executor->smem_bytes);
                            { auto* executor = ctx.executor; ANDES_STATS_INC(stats_cdp_launches); (void)executor; }
                            andes::global_free(next_task);
                            launched_inline = true; ANDES_FPROF_COUNT(K_INLINE_LAUNCH);
                        }
                    }
                    if (!launched_inline)
#endif
                    // Submit the task to next round so it gets executed
                    ctx.executor->submit(next_task, ctx.round);
                    }  // end if (!launched_inline_in_place)
                    }  // end if (ctx.block_id == 0): spawn once per logical task

                }

                // Always stop current chain - for_each is a terminal point
                // whether it spawns work or not (all block threads).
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

#ifdef ANDES_DEBUG
                printf("SET_TABLE_SIZE: tid=%llu capacity=%llu\n", ctx.get_task_id(), capacity);
#endif

                // Allocate and store capacity metadata
                void* meta_mem = andes::global_malloc(sizeof(TableCapacityMetadata));
                auto* meta = new(meta_mem) TableCapacityMetadata(capacity);
                ctx.current_task->reducer_ptr = meta;

#ifdef ANDES_DEBUG
                printf("SET_TABLE_SIZE: tid=%llu stored metadata at %p\n", ctx.get_task_id(), meta);
#endif

                // Pass through args unchanged
                return current_args;
            }
            else if constexpr (holder.operation == operator_type::CARRY) {
                // CARRY: Apply holder to get nested tuple, store carried data in carry_ptr.
                //
                // Monadic-aware: parent may deliver a single Maybe-arg. Empty
                // short-circuits the entire downstream chain (no lambda call,
                // no carry stored, no continuation). Present unwraps to T,
                // calls the lambda with raw T (lift_carry_dispatch_v on the
                // holder makes the return type CudaTuple<carried, passthrough>),
                // stashes the carried half, and continues downstream with
                // passthrough as concrete types.
                using parent_args_tuple_c = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_carry_v =
                    parent_args_tuple_c::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple_c>;

                if constexpr (monadic_carry_v) {
                    auto const& maybe_first = current_args.template get<0>();
                    using inner_t = typename ::andes::monad_traits<
                        std::remove_cv_t<std::remove_reference_t<decltype(maybe_first)>>>::value_type;
                    using unwrapped_pack_t = ArgPack<inner_t>;
                    using success_type = decltype(execute_chain<Index + 1>(
                        std::declval<unwrapped_pack_t&>(), ctx));

                    if (!maybe_first.has_value()) {
                        ctx.filter_passed = false;
                        ctx.was_skipped = true;
                        return success_type{};
                    }

                    unwrapped_pack_t unwrapped_pack = make_arg_pack(*maybe_first);
                    auto result = unwrapped_pack.apply_with_context(holder.lambda, ctx);

                    auto carried_data = result.template get<0>();
                    auto passthrough_args = result.template get<1>();

                    if (ctx.get_task_id() == 0) {
                        using carry_tuple_type = decltype(carried_data);
                        void* carry_mem = andes::global_malloc(sizeof(carry_tuple_type));
                        auto* carry_ptr_typed = new(carry_mem) carry_tuple_type(carried_data);
                        ctx.current_task->carry_ptr = carry_ptr_typed;
                    }

                    auto next_args = tuple_to_argpack(passthrough_args);
                    return execute_chain<Index + 1>(next_args, ctx);
                } else {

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
                }  // end else (non-monadic)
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
                // BUILD_METADATA: allocate reducer/vector for upcoming REDUCE/AGGREGATE operation.
                // Only block_id 0 allocates and sets reducer_ptr: with the metadata
                // now inheriting the group's block_size (metadata_segments.cuh), the
                // chain runs on all block threads, but the reducer must be allocated
                // once per logical task. The downstream for_each spawn (also block_id 0)
                // and child tasks read reducer_ptr from the same thread / post-spawn
                // threadfence. (No-op at block_size==1, where block_id is always 0.)
                if (ctx.block_id == 0) {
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
                } else if constexpr (holder.meta_type == metadata_type::DETERMINISTIC_REDUCE) {
                    // Hyperreducer metadata. Same lookup pattern as REDUCE, but allocate
                    // DeterministicReducerMetadata — the upstream spawn site (FOR_EACH)
                    // will fill in view_slots / fanout / pending before children run.
                    using injected_chain_type = typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                    using full_holder_chain = typename ConvertTupleToHolderChain<injected_chain_type>::type;

                    constexpr size_t det_reduce_index =
                        FindDeterministicReduceIndex<full_holder_chain, Index, full_holder_chain::num_holders>::value;
                    static_assert(det_reduce_index < full_holder_chain::num_holders,
                                  "DETERMINISTIC_REDUCE not found in flow");

                    using det_reduce_holder_type = typename full_holder_chain::template holder_at<det_reduce_index>;
                    using reducer_type = std::decay_t<decltype(det_reduce_holder_type::lambda)>;

                    void* mem = andes::global_malloc(sizeof(DeterministicReducerMetadata<reducer_type>));
                    andes_assert(mem != nullptr,
                                 "global_malloc returned nullptr for DeterministicReducerMetadata; allocator likely exhausted\n");
                    auto* meta = new(mem) DeterministicReducerMetadata<reducer_type>(reducer_type{});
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
                } else if constexpr (holder.meta_type == metadata_type::DETERMINISTIC_AGGREGATE) {
                    // Mirror of AGGREGATE's BUILD_METADATA path: deduce the
                    // DETERMINISTIC_AGGREGATE lambda's element type T (stripping
                    // the LocalVector wrapper if the lambda returns one for the
                    // Phase 2 variable-count path), allocate
                    // DeterministicAggregateMetadata<T> with vector=nullptr.
                    // The cascade's terminal pass populates the vector and
                    // queues EXTRACT_AGGREGATE_RESULT; we don't allocate the
                    // vector here (size isn't known until the FOR_EACH expands).
                    constexpr size_t det_agg_index = holder.source_index;

                    using det_agg_input_args = typename GetInputTypesAt<flow_type_pairs, det_agg_index>::type;
                    using original_flow_tuple = typename std::remove_reference_t<TaskPathType>::flow_chain_type;
                    using original_flow_type = typename ConvertTupleToHolderChain<original_flow_tuple>::type;
                    using det_agg_holder_type = typename original_flow_type::template holder_at<det_agg_index>;
                    using det_agg_lambda_return =
                        typename ApplyArgsToHolderWithContext<det_agg_holder_type, DummyContext, det_agg_input_args>::type;
                    using result_type = typename det_agg_element_of<det_agg_lambda_return>::type;

                    void* meta_mem = andes::global_malloc(sizeof(DeterministicAggregateMetadata<result_type>));
                    andes_assert(meta_mem != nullptr,
                                 "global_malloc returned nullptr for DeterministicAggregateMetadata; allocator likely exhausted\n");
                    auto* meta = new(meta_mem) DeterministicAggregateMetadata<result_type>();
                    meta->guaranteed_first = holder.guaranteed_first;
                    meta->chained_free_ptr = ctx.current_task->reducer_ptr;
                    ctx.current_task->reducer_ptr = meta;
                } else if constexpr (holder.meta_type == metadata_type::CLOSE) {
                    // Use pre-computed type information from FlowTask
                    constexpr size_t close_index = holder.source_index;
                    
                    // Get input args for close operation
                    using close_input_args = typename GetInputTypesAt<flow_type_pairs, close_index>::type;
                    
                    // Close stores the input args directly (identity)
                    using close_stored_type = close_input_args;
                    
                    // No-consumer close (decided at compile time + three null checks): this is
                    // the flow's LAST close, the final group is a lone CLOSE_PASSTHROUGH (whose
                    // only job is freeing this metadata), no SUBFLOW is in the path and the
                    // result carries no DeviceFuture. With no result future / carry / parent
                    // reducer on the task, nothing ever reads the close's result -- so build no
                    // metadata at all; the close paths (typed and generic) treat a null
                    // metadata as "no continuation".
                    using TP_ = std::remove_reference_t<TaskPathType>;
                    constexpr bool close_has_no_consumer = [] {
                        if constexpr (!ANDES_CLOSE_ELIDE_TAIL || argpack_has_device_future<close_stored_type>::value) {
                            return false;
                        } else {
                            using lc_chain = typename ConvertTupleToHolderChain<typename TP_::injected_chain_type>::type;
                            using orig_chain = typename ConvertTupleToHolderChain<typename TP_::flow_chain_type>::type;
                            constexpr bool path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                                return ((lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                                         lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                            }(std::make_index_sequence<lc_chain::num_holders>{});
                            constexpr bool last_close = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                                return ((Is <= close_index || orig_chain::template holder_at<Is>::operation != operator_type::CLOSE) && ...);
                            }(std::make_index_sequence<orig_chain::num_holders>{});
                            using LG = std::decay_t<decltype(std::declval<typename TP_::fused_groups_type>().template get<TP_::task_count - 1>())>;
                            using LHC = decltype(HolderChain(std::declval<LG>()));
                            return !path_has_subflow && last_close && LHC::num_holders == 1 &&
                                   LHC::template holder_at<0>::operation == operator_type::CLOSE_PASSTHROUGH;
                        }
                    }();
                    // Metadata-free close (ANDES_CLOSE_ELIDE_META): the close's group is
                    // statically filter-free -- for_each -> [transform ->] close -- so with a
                    // single spawning task its only surviving "first" task is logical task 0,
                    // which is exactly who the typed fast path (run_typed_close_task) and the
                    // generic CLOSE's null-metadata branch forward from. No SUBFLOW in the
                    // path, so nothing raises pending_defers; no monadic args (whose empty
                    // tasks must not win). The metadata would only carry the winner flag.
                    using elide_lc_chain = typename ConvertTupleToHolderChain<typename TP_::injected_chain_type>::type;
                    constexpr bool elide_path_has_subflow = []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                        return ((elide_lc_chain::template holder_at<Is>::operation == operator_type::SUBFLOW ||
                                 elide_lc_chain::template holder_at<Is>::operation == operator_type::DEVICE_SUBFLOW) || ...);
                    }(std::make_index_sequence<elide_lc_chain::num_holders>{});
                    // Group-level shape: this group ends in the spawning FOR_EACH and the
                    // group it spawns is exactly [TRANSFORM, CLOSE] or [CLOSE] -- so the close
                    // runs as ONE task over all of the for_each's elements (operators that do
                    // not fuse, e.g. a .close<32>() after a block-1 transform, give one close
                    // task per element and still need the shared winner flag).
                    constexpr bool elide_shape = [] {
                        if constexpr (TaskIndex + 1 >= TP_::task_count ||
                                      HolderChainType::template holder_at<HolderChainType::num_holders - 1>::operation != operator_type::FOR_EACH) {
                            return false;
                        } else {
                            using SG = std::decay_t<decltype(std::declval<typename TP_::fused_groups_type>().template get<TaskIndex + 1>())>;
                            using SHC = decltype(HolderChain(std::declval<SG>()));
                            if constexpr (SHC::num_holders == 1)
                                return SHC::template holder_at<0>::operation == operator_type::CLOSE;
                            else if constexpr (SHC::num_holders == 2)
                                return SHC::template holder_at<0>::operation == operator_type::TRANSFORM &&
                                       SHC::template holder_at<1>::operation == operator_type::CLOSE;
                            else return false;
                        }
                    }();
                    constexpr bool elide_monadic = close_args_first_is_monadic<close_stored_type>::value;
                    constexpr bool close_meta_elidable = ANDES_CLOSE_ELIDE_META && elide_shape && !elide_path_has_subflow &&
                                                         !elide_monadic && !argpack_has_device_future<close_stored_type>::value;
                    if (close_has_no_consumer && ctx.current_task->future_ptr == nullptr &&
                        ctx.current_task->parent_reducer_ptr == nullptr && ctx.current_task->carry_ptr == nullptr) {
                        ctx.current_task->reducer_ptr = nullptr;
                    } else if (close_meta_elidable && BlockSize == 1 && ctx.current_task->n_threads_in_task == 1) {
                        ctx.current_task->reducer_ptr = nullptr;
                    } else {
                        // Allocate CloseMetadata
                        void* close_meta_mem = andes::global_malloc(sizeof(CloseMetadata<close_stored_type>));
                        auto* close_meta = new(close_meta_mem) CloseMetadata<close_stored_type>();
                        close_meta->guaranteed_first = holder.guaranteed_first;
                        ctx.current_task->reducer_ptr = close_meta;
                    }
                } else if constexpr (holder.meta_type == metadata_type::AGGREGATE_BY_KEY) {
                    // Read capacity from the TableCapacityMetadata set by set_table_size
                    auto* capacity_meta = reinterpret_cast<TableCapacityMetadata*>(ctx.current_task->reducer_ptr);

                    uint64_t capacity = capacity_meta->capacity;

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
                }  // end if (ctx.block_id == 0): allocate metadata once per logical task
                __threadfence();  // publish reducer_ptr before the chain continues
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

                // Monadic-skip detection: if current_args is a single monadic
                // value (e.g. Maybe<T>) and it's empty, this task contributes
                // nothing — skip the accumulate AND the try_finalize gate.
                // Present values get unwrapped (the user's reducer takes the
                // inner type, not the Maybe). If all tasks are empty, no
                // EXTRACT is spawned and the future is marked skipped by the
                // framework's finalize_all() — same path as filter-drops-all.
                using args_tuple_for_reduce = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_reduce =
                    args_tuple_for_reduce::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<args_tuple_for_reduce>;

                bool reduce_should_run = true;
                if constexpr (monadic_reduce) {
                    auto const& maybe_first = current_args.template get<0>();
                    reduce_should_run = maybe_first.has_value();
                }

                // Only one thread per block should reduce
                if (ctx.get_block_rank() == 0 && reduce_should_run) {
                    auto old_value = [&]() {
                        if constexpr (monadic_reduce) {
                            // Unwrap the single Maybe<T> and hand the inner
                            // value to the reducer in a new arg pack.
                            auto const& m = current_args.template get<0>();
                            auto unwrapped = make_arg_pack(*m);
                            return unwrapped.apply_with_context(reducer, ctx);
                        } else {
                            return current_args.apply_with_context(reducer, ctx);
                        }
                    }();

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
            else if constexpr (holder.operation == operator_type::DETERMINISTIC_REDUCE) {
                static_assert(Index + 1 >= num_holders,
                             "DETERMINISTIC_REDUCE must be the last operation in a fused group");

                using reducer_type = std::decay_t<decltype(holder.lambda)>;
                using det_value_type = typename reducer_type::value_type;

                auto* meta = static_cast<DeterministicReducerMetadata<reducer_type>*>(ctx.current_task->reducer_ptr);
                auto* view = static_cast<DetView<det_value_type>*>(ctx.current_task->det_view_array);
                andes_assert(view != nullptr,
                             "DETERMINISTIC_REDUCE: det_view_array is null — upstream spawn site missing?\n");

                // One contribution per logical task (block_rank 0).
                if (ctx.get_block_rank() == 0) {
                    // Pull the per-task value. Use apply_with_context with a
                    // passthrough so DeviceFuture<T>* args (from subflow,
                    // while_loop, etc.) get unwrapped + CudaTuple-flattened,
                    // matching how the regular REDUCE op consumes its args.
                    auto val = current_args.apply_with_context(
                        [] __device__ (auto& /*ctx_*/, auto v) { return v; }, ctx);

                    // Body slot index. Two sources contribute:
                    //   - det_view_slot_idx on the task itself: meaningful for
                    //     single-thread tasks (recurse continuations) where the
                    //     spawn site stamped the index at task creation. Those
                    //     spawn sites always use slots_per_child=2 (recurse can
                    //     re-call ctx.subtask), so the stride baked into
                    //     det_view_slot_idx is 2.
                    //   - slots_per_child * ctx.get_task_id(): meaningful for
                    //     multi-thread tasks (FOR_EACH children) where every
                    //     CUDA thread maps to a distinct logical_tid;
                    //     det_view_slot_idx is 0 on those tasks since one task
                    //     object backs many slots. Read the stride from the
                    //     view itself so the FOR_EACH stride-1 case works.
                    // The two never both contribute, so we just add them.
                    const uint32_t spc = view->slots_per_child;
                    uint64_t body_slot = ctx.current_task->det_view_slot_idx
                                         + ctx.get_task_id() * spc;
                    andes_assert(body_slot < view->slot_count(),
                                 "DETERMINISTIC_REDUCE: slot index out of bounds (logical_tid=",
                                 ctx.get_task_id(), ", slot_count=", view->slot_count(), ")\n");
                    view->slots()[body_slot] = static_cast<det_value_type>(val);
                    __threadfence();

                    // Two cases:
                    //  (a) No ctx.subtask was called by this tid's body. With
                    //      slots_per_child=2 the subtree slot stays at identity
                    //      and we claim both slots in one atomicSub by 2; with
                    //      slots_per_child=1 there's only the body slot to
                    //      claim — atomicSub by 1.
                    //  (b) ctx.subtask was called K>=1 times. A SubtreeChain
                    //      exists; claim the body slot now (1-decrement) and
                    //      release the body token on the chain. Whoever drains
                    //      chain.pending to 0 runs the chain merge, writes the
                    //      folded value into the subtree slot, and atomicSubs
                    //      parent_view.pending by 1 for the subtree slot. This
                    //      case only arises when slots_per_child==2 — a
                    //      simple-segment FOR_EACH (slots_per_child=1) has no
                    //      RECURSE between it and DETERMINISTIC_REDUCE, so no
                    //      ctx.subtask can ever fire here.
                    auto* chain = static_cast<SubtreeChain<det_value_type>*>(ctx.det_subtask_chain);
                    uint32_t dec = (chain == nullptr) ? spc : 1u;
                    uint32_t prev_view = atomicSub(&view->pending, dec);
                    bool view_done = (prev_view == dec);

                    if (chain != nullptr) {
                        // Release the body token on the chain. If we're the
                        // last one (all sub-DetView folds already completed),
                        // run the merge here.
                        uint32_t prev_chain = atomicSub(&chain->pending, 1u);
                        if (prev_chain == 1u) {
                            det_value_type acc = chain->identity;
                            uint32_t total = chain->count;
                            SubtreeChunk<det_value_type>* cur = chain->head;
                            uint32_t i = 0;
                            while (cur != nullptr && i < total) {
                                uint32_t in_chunk = total - i;
                                if (in_chunk > SubtreeChunk<det_value_type>::CAPACITY) {
                                    in_chunk = SubtreeChunk<det_value_type>::CAPACITY;
                                }
                                for (uint32_t k = 0; k < in_chunk; ++k) {
                                    acc = reducer_type::combine(acc, cur->slots[k]);
                                }
                                i += in_chunk;
                                auto* next_chunk = cur->next;
                                andes::global_free(cur);
                                cur = next_chunk;
                            }
                            view->slots()[body_slot + 1u] =
                                reducer_type::combine(view->slots()[body_slot + 1u], acc);
                            // Flag the view so its eventual fold knows to iterate
                            // subtree slots (not just body slots).
                            atomicOr(&view->has_subtree, 1u);
                            __threadfence();
                            uint32_t prev_subtree = atomicSub(&view->pending, 1u);
                            if (prev_subtree == 1u) view_done = true;
                            andes::global_free(chain);
                        }
                    }

                    if (view_done) {
                        // I'm the last writer for this DetView — fold inline
                        // if small, else launch a parallel JoinTask. The
                        // helper walks the cascade up the parent chain inline,
                        // eliminating per-level JoinTask launches for
                        // tree-recurse pipelines.
                        using JoinTask = DeterministicJoinTask<
                            reducer_type,
                            std::remove_reference_t<TaskPathType>,
                            TaskIndex + 1,
                            InitialArgsTuple,
                            std::decay_t<decltype(current_args)>,
                            std::remove_reference_t<decltype(*ctx.executor)>>;

                        JoinTask::fold_view_or_spawn(
                            view, meta, task_path_ptr, ctx.executor,
                            current_args, meta->guaranteed_first, ctx.round,
                            this->reducer_ptr, this->future_ptr, this->carry_ptr,
                            this->parent_reducer_ptr, ctx.is_first);
                    }
                }
                ctx.filter_passed = false;

                // Result is extracted by EXTRACT_REDUCER_RESULT downstream.
                return make_arg_pack();
            }
            else if constexpr (holder.operation == operator_type::DETERMINISTIC_AGGREGATE) {
                // deterministic_aggregate handler. Three shapes (compile-time):
                //   Phase 1 (stride-1, scalar lambda return T):
                //       slot stores T directly; last writer walks slots into a CV.
                //   Phase 2 (stride-1, LocalVector<T>* lambda return):
                //       leaf copies LocalVector contents into a per-leaf global
                //       buffer; slot stores LeafContrib<T>{data, count}; last
                //       writer walks slots into a CV freeing per-leaf buffers.
                //   Phase 3 (stride-2, RECURSE in segment):
                //       slot type is LeafContrib<T> (even for scalar lambdas —
                //       scalar leaves wrap their T in a 1-element buffer).
                //       Each leaf writes a body slot at det_view_slot_idx +
                //       tid*spc. ctx.subtask calls during a recurse body
                //       attach AggregateSubtreeChain<T>; the chain drain
                //       writes the concatenated subtree contribution into the
                //       body's subtree slot at body_slot+1. When the view's
                //       pending drains, the cascade walks slots → concat
                //       buffer → writes LeafContrib into parent's slot or
                //       parent chain slot → atomicSubs parent_pending →
                //       repeats. At root (parent==nullptr && parent_chain==
                //       nullptr) the concatenated buffer is copied into a
                //       ConcurrentVector and EXTRACT_AGGREGATE_RESULT is
                //       queued.
                static_assert(Index + 1 >= num_holders,
                              "DETERMINISTIC_AGGREGATE must be the last operation in a fused group");

                using det_agg_lambda_return =
                    std::decay_t<decltype(current_args.apply_with_context(holder.lambda, ctx))>;
                using det_agg_element_type =
                    typename det_agg_element_of<det_agg_lambda_return>::type;
                constexpr bool det_agg_is_vec =
                    is_local_vector_ptr<det_agg_lambda_return>::value;

                // Re-derive the same stride-2 decision the FOR_EACH spawn site
                // used. Both sites observe the same TaskPathType and the same
                // injected holder chain, so the answer agrees by construction.
                using injected_chain_type_ah =
                    typename std::remove_reference_t<TaskPathType>::injected_chain_type;
                using full_holder_chain_ah =
                    typename ConvertTupleToHolderChain<injected_chain_type_ah>::type;
                constexpr size_t det_agg_idx_ah =
                    FindDeterministicAggregateIndex<full_holder_chain_ah, 0, full_holder_chain_ah::num_holders>::value;
                constexpr bool agg_needs_subtree =
                    AggregateNeedsSubtreeSlots<full_holder_chain_ah, det_agg_idx_ah>::value;

                using det_agg_slot_type = std::conditional_t<
                    det_agg_is_vec || agg_needs_subtree,
                    LeafContrib<det_agg_element_type>,
                    det_agg_element_type>;
                using det_agg_meta_type = DeterministicAggregateMetadata<det_agg_element_type>;
                auto* meta_for_return = static_cast<det_agg_meta_type*>(ctx.current_task->reducer_ptr);

                if constexpr (agg_needs_subtree) {
                    // ── Phase 3 path: new AggNode / AggOp / AggSlot. ──
                    // The cascade is built via agg_cascade_up; Phase 2 and
                    // Phase 3 finalisation happen via AggMaterializeLevelTask /
                    // AggEpilogueTask (see agg_phase3_join.cuh).
                    // `agg_needs_stride2_ah` mirrors the spawn site's
                    // tighter stride-2 check (RECURSE/SUBFLOW/WHILE_LOOP
                    // only — nested FOR_EACH alone uses stride-1).
                    constexpr bool agg_needs_stride2_ah =
                        AggregateNeedsStride2<full_holder_chain_ah, det_agg_idx_ah>::value;
                    using EE   = det_agg_element_type;
                    using NodeT = AggNode<EE>;
                    using SlotT = AggSlot<EE>;
                    using ChainT = AggChain<EE>;

                    if (ctx.get_block_rank() == 0) {
                        auto element = current_args.apply_with_context(holder.lambda, ctx);
                        auto* node = static_cast<NodeT*>(ctx.current_task->det_aggregate_view);
                        andes_assert(node != nullptr,
                                     "DET_AGGREGATE Phase 3: AggNode is null\n");

#ifdef ANDES_PHASE3_TIMING
                        // One-shot probes for first/last leaf observation,
                        // gated by atomicCAS so contention is bounded: only
                        // one leaf in the whole flow wins each cell. The
                        // earlier atomicMin/Max-from-every-leaf version
                        // added 25 ms of contention overhead by itself, so
                        // it lied about the actual leaf duration. This
                        // gates each cell to a single global atomic.
                        {
                            unsigned long long _t;
                            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t));
                            // first_leaf_ns: stays at -1 until first claim.
                            // Other leaves see != -1 and skip the CAS.
                            if (node->op->first_leaf_ns == (unsigned long long)(-1)) {
                                atomicCAS(&node->op->first_leaf_ns,
                                          (unsigned long long)(-1), _t);
                            }
                            // last_leaf_ns: per-warp atomicMax (1 atomic per
                            // 32 lanes via warp-level max), not per leaf.
                            // Use the lane's _t directly — they'll all be
                            // within tens of ns of each other anyway.
                            namespace cg = cooperative_groups;
                            auto warp = cg::tiled_partition<32>(cg::this_thread_block());
                            unsigned long long warp_t =
                                cg::reduce(warp, _t, cg::greater<unsigned long long>());
                            if (warp.thread_rank() == 0) {
                                atomicMax(&node->op->last_leaf_ns, warp_t);
                            }
                        }
#endif

                        // spc=2 only for chains that may write both body
                        // and subtree slots for the same logical_tid
                        // (RECURSE / SUBFLOW / WHILE_LOOP). Pure nested
                        // FOR_EACH uses stride-1: each child claims a
                        // single slot, no ctx.subtask possible.
                        constexpr uint32_t spc = agg_needs_stride2_ah ? 2u : 1u;
                        const uint64_t body_slot =
                            ctx.current_task->det_view_slot_idx + ctx.get_task_id() * spc;
                        andes_assert(body_slot < node->fanout,
                                     "DET_AGGREGATE Phase 3: body_slot ", body_slot,
                                     " out of bounds (fanout=", node->fanout, ")\n");

                        // Write leaf data into body_slot.
                        if constexpr (det_agg_is_vec) {
                            // Steal LocalVector's global-memory backing buffer
                            // directly (see Phase 2 path above for rationale).
                            uint64_t count = (element != nullptr) ? element->size() : 0;
                            EE* buf = nullptr;
                            if (element != nullptr && count > 0) {
                                buf = element->detach();
                            }
                            node->slots()[body_slot] = SlotT{
                                count, agg_pack_leaf<EE>(buf)
                            };
                            if (element != nullptr) element->release();
                        } else {
                            // Scalar — try inline; fallback to leaf buf.
                            if constexpr (agg_inline_fits<EE>::value) {
                                node->slots()[body_slot] = SlotT{
                                    1u,
                                    agg_pack_inline_p3<EE>(static_cast<EE>(element))
                                };
                            } else {
                                void* bm = andes::global_malloc(sizeof(EE));
                                andes_assert(bm != nullptr,
                                             "DET_AGGREGATE Phase 3 scalar: buf alloc failed\n");
                                auto* buf = static_cast<EE*>(bm);
                                buf[0] = static_cast<EE>(element);
                                node->slots()[body_slot] = SlotT{
                                    1u, agg_pack_leaf<EE>(buf)
                                };
                            }
                        }
                        __threadfence();

                        // Decrement pending; handle chain release. Chains
                        // only exist when ctx.subtask was called inside a
                        // RECURSE/WHILE body — that requires stride-2 by
                        // construction, so the stride-1 fast path can
                        // assume chain==nullptr at compile time.
                        bool node_done = false;
                        ChainT* chain = nullptr;
                        if constexpr (agg_needs_stride2_ah) {
                            chain = static_cast<ChainT*>(ctx.det_subtask_chain);
                        }
                        const uint32_t dec = (chain == nullptr) ? spc : 1u;
                        // Phase 3 leaf-write coalesce: at Billion scale 1B
                        // leaves do this atomicSub on `node->pending` with
                        // 1024 contenders per node. When a warp's lanes all
                        // target the same node and have the same `dec`,
                        // coalesce into one atomicSub per warp; otherwise
                        // fall back to per-lane (chain mixes break the
                        // uniformity precondition). __match_all_sync
                        // returns the same predicate for every participating
                        // lane, so the if-branch is uniform within the warp.
                        const uint32_t lane_mask = __activemask();
                        int chain_pred;
                        const uint32_t same_node = __match_all_sync(lane_mask, reinterpret_cast<uintptr_t>(node), &chain_pred);
                        const uint32_t any_chain_mask = __ballot_sync(lane_mask, chain != nullptr);
                        const bool warp_can_coalesce =
                            (same_node == lane_mask) && (any_chain_mask == 0u);
                        uint32_t prev_node;
                        if (warp_can_coalesce) {
                            prev_node = warp_coalesced_atomic_sub_u32(&node->pending, dec);
                        } else {
                            prev_node = atomicSub(&node->pending, dec);
                        }
                        node_done = (prev_node == dec);

                        if constexpr (agg_needs_stride2_ah) {
                            if (chain != nullptr) {
                                uint32_t prev_chain = atomicSub(&chain->pending, 1u);
                                if (prev_chain == 1u) {
                                    __threadfence();
                                    uint64_t chain_total = agg_chain_total<EE>(chain);
                                    chain->total_elements = chain_total;
                                    node->slots()[body_slot + 1u] = SlotT{
                                        chain_total, agg_pack_chain<EE>(chain)
                                    };
                                    __threadfence();
                                    uint32_t prev_sub = atomicSub(&node->pending, 1u);
                                    if (prev_sub == 1u) node_done = true;
                                }
                            }
                        }

                        if (node_done) {
                            ctx.current_task->det_aggregate_view = nullptr;
                            agg_cascade_up<EE, TaskPathType, TaskIndex + 1,
                                           InitialArgsTuple,
                                           std::decay_t<decltype(current_args)>,
                                           std::remove_reference_t<decltype(*ctx.executor)>>(
                                node, task_path_ptr, ctx.executor, current_args,
                                this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                this->parent_reducer_ptr,
                                meta_for_return->guaranteed_first, ctx.round);
                        }
                    }

                    ctx.filter_passed = false;
                    DetAggResult<det_agg_element_type>* vec_for_return = nullptr;
                    if (meta_for_return != nullptr) {
                        vec_for_return = meta_for_return->vector;
                    }
                    return make_arg_pack(vec_for_return);
                }

                // ── Phase 1/2 path: existing DetAggregateView code below. ──

                if (ctx.get_block_rank() == 0) {
                    auto element = current_args.apply_with_context(holder.lambda, ctx);

                    auto* view = static_cast<DetAggregateView<det_agg_slot_type>*>(
                        ctx.current_task->det_aggregate_view);
                    andes_assert(view != nullptr,
                                 "DETERMINISTIC_AGGREGATE: det_aggregate_view is null — upstream spawn site missing?\n");

                    // Body slot. Phase 1/2: spc==1 and det_view_slot_idx==0
                    // for FOR_EACH children, so body_slot == get_task_id(),
                    // matching the original Phase 1 fast path. Phase 3: spc
                    // ==2 and det_view_slot_idx is the per-task offset stamped
                    // by recurse continuation plumbing (or 0 for the root
                    // FOR_EACH); body_slot = det_view_slot_idx + tid*2.
                    const uint32_t spc = view->slots_per_child;
                    const uint64_t body_slot =
                        ctx.current_task->det_view_slot_idx + ctx.get_task_id() * spc;
                    andes_assert(body_slot < view->slot_count(),
                                 "DETERMINISTIC_AGGREGATE: slot index out of bounds (body_slot=",
                                 body_slot, ", slot_count=", view->slot_count(), ")\n");

                    // Write the leaf's contribution into body_slot.
                    if constexpr (det_agg_is_vec) {
                        // Phase 2 / Phase 3 vector: the lambda's LocalVector
                        // already owns a global-memory buffer (populated by
                        // push_back). Steal that buffer directly as the slot's
                        // LeafContrib.data — saves one global_malloc + a per-
                        // element copy + one global_free per leaf, halving the
                        // gallatin traffic at scale (50 M ops → 25 M ops on
                        // the 24 M-leaf vec test).
                        uint64_t count = (element != nullptr) ? element->size() : 0;
                        det_agg_element_type* buf = nullptr;
                        if (element != nullptr && count > 0) {
                            buf = element->detach();
                        }
                        view->slots()[body_slot] = LeafContrib<det_agg_element_type>{buf, count};
                        // detach() left LocalVector empty, so release() is a
                        // no-op for stolen buffers. We still call it to free
                        // the underlying data_ in degenerate cases (e.g. the
                        // LocalVector grew past size_ and we didn't take it).
                        if (element != nullptr) {
                            element->release();
                        }
                    } else if constexpr (agg_needs_subtree) {
                        // Phase 3 scalar: store the value in the LeafContrib
                        // slot (uniform shape with subtree slots).
                        //
                        // Fast path — for E that fits in the inline-encoded
                        // data field (sizeof(E) <= 4), pack the value
                        // directly into slot.data with AGG_TAG_INLINE. No
                        // per-leaf global_malloc, no per-leaf free at
                        // finalize. Dominant perf win on stride-2 scalar
                        // workloads (LargeRoot etc.).
                        //
                        // Fallback — for E that doesn't fit, wrap in a
                        // 1-element global buffer (AGG_TAG_LEAF, freed by
                        // the finalize walker).
                        if constexpr (agg_inline_fits<det_agg_element_type>::value) {
                            view->slots()[body_slot] = LeafContrib<det_agg_element_type>{
                                agg_pack_inline<det_agg_element_type>(
                                    static_cast<det_agg_element_type>(element)),
                                1u
                            };
                        } else {
                            void* buf_mem = andes::global_malloc(sizeof(det_agg_element_type));
                            andes_assert(buf_mem != nullptr,
                                         "DETERMINISTIC_AGGREGATE: per-leaf scalar wrap alloc failed\n");
                            auto* buf = static_cast<det_agg_element_type*>(buf_mem);
                            buf[0] = static_cast<det_agg_element_type>(element);
                            view->slots()[body_slot] = LeafContrib<det_agg_element_type>{buf, 1u};
                        }
                    } else {
                        // Phase 1 fast path: direct scalar store.
                        view->slots()[body_slot] = static_cast<det_agg_element_type>(element);

                        // ── Lock-free finalize: logical_tid 0 submits the
                        // finalize task for the next round (X = ctx.round + 1).
                        // Round transitions (cudaStreamTailLaunch) are the
                        // natural barrier — by the time the finalize runs, the
                        // whole leaf kernel has completed and all 1 B slot
                        // writes are visible. No atomicSub on view->pending
                        // anywhere; this is the degenerate single-node case
                        // of the planned parallel-tree aggregate model
                        // (see agg_phase1_join.cuh).
                        if constexpr (!agg_needs_subtree) {
                            if (ctx.get_task_id() == 0) {
                                using E_local = det_agg_element_type;
                                using FinT = Phase1FlatFinalizeTask<
                                    E_local, TaskPathType,
                                    /*ContinuationIndex=*/TaskIndex + 1,
                                    InitialArgsTuple,
                                    std::decay_t<decltype(current_args)>,
                                    std::remove_reference_t<decltype(*ctx.executor)>>;
                                void* fm = andes::global_malloc(sizeof(FinT));
                                andes_assert(fm != nullptr,
                                             "DET_AGGREGATE: Phase1 finalize task alloc failed\n");
                                auto* ft = new (fm) FinT(
                                    view, meta_for_return, view->slot_count(),
                                    task_path_ptr, ctx.executor, current_args,
                                    meta_for_return->guaranteed_first);
                                ft->reducer_ptr        = this->reducer_ptr;
                                ft->future_ptr         = this->future_ptr;
                                ft->carry_ptr          = this->carry_ptr;
                                ft->parent_reducer_ptr = this->parent_reducer_ptr;
                                __threadfence();
                                // defer() (not submit) → holder_queue, which
                                // the executor checks every round and keeps
                                // alive until drained. submit(ft, round+1)
                                // lands in a specific future-round queue
                                // that the executor's "no work, terminate"
                                // check doesn't see, so it can shut down
                                // before reading our finalize.
                                ctx.executor->defer(ft);
                            }
                        }
                    }
                    __threadfence();

                    // Decrement pending. Mirrors det_reduce: stride-2 with no
                    // chain claims both slots in one atomicSub by spc;
                    // stride-2 with chain claims only the body slot now (the
                    // chain drain claims the subtree slot when it lands).
                    bool view_done = false;
                    if constexpr (agg_needs_subtree) {
                        auto* chain = static_cast<AggregateSubtreeChain<det_agg_element_type>*>(
                            ctx.det_subtask_chain);
                        const uint32_t dec = (chain == nullptr) ? spc : 1u;
                        uint32_t prev_view = atomicSub(&view->pending, dec);
                        view_done = (prev_view == dec);

                        if (chain != nullptr) {
                            // Release the body token on the chain. If we're
                            // the last (all sub-view cascades already landed),
                            // signal the chain into the parent subtree slot.
                            uint32_t prev_chain = atomicSub(&chain->pending, 1u);
                            if (prev_chain == 1u) {
                                // Consumer-side fence: the other contributors
                                // (sub-view cascades) all wrote their tagged
                                // LeafContrib into chunk slots then
                                // __threadfence()'d before their atomicSub
                                // on chain->pending. Fence here so our reads
                                // of chunk slot counts (in aggregate_chain_total)
                                // see those writes.
                                __threadfence();
                                // Deferred-flatten: write a tagged chain
                                // pointer into the subtree slot. count =
                                // total elements in the chain (sum of chunk
                                // slot counts). The chain and its chunks are
                                // freed by the AggregateFinalizeTask walker.
                                uint64_t chain_total =
                                    aggregate_chain_total<det_agg_element_type>(chain);
                                view->slots()[body_slot + 1u] = LeafContrib<det_agg_element_type>{
                                    agg_tag_chain<det_agg_element_type>(chain), chain_total
                                };
                                atomicOr(&view->has_subtree, 1u);
                                __threadfence();
                                uint32_t prev_subtree = atomicSub(&view->pending, 1u);
                                if (prev_subtree == 1u) view_done = true;
                            }
                        }
                    } else if constexpr (det_agg_is_vec) {
                        // Phase 2 stride-1 vec: still uses the warp-coalesced
                        // atomicSub to detect drain → triggers the Phase 2
                        // scan+gather pipeline. (Could be moved to the same
                        // round-based pre-queued scheme as Phase 1 below
                        // once the scan task can be parameterised at spawn
                        // time — see agg_phase1_join.cuh for the rationale.)
                        uint32_t prev = warp_coalesced_atomic_sub_u32(&view->pending, 1u);
                        view_done = (prev == 1u);
                    } else {
                        // Phase 1 stride-1 scalar flat: NO atomic. The
                        // finalize task was pre-queued at the FOR_EACH
                        // spawn site for round + 2; round transitions are
                        // the natural barrier. Leaves just write their slot
                        // and exit. `view_done` stays false here so the
                        // `if (view_done)` branch below is not taken.
                        // (See agg_phase1_join.cuh.)
                    }

                    if (view_done) {
                        if constexpr (agg_needs_subtree) {
                            // Phase 3: dispatch to aggregate_cascade_finalize.
                            // The cascade is signal-only — at each intermediate
                            // level it writes a tagged LeafContrib into the
                            // parent slot, atomicSubs parent.pending, and
                            // either stops or continues up. At root it
                            // submits AggregateFinalizeTask (TILE=256 threads)
                            // which walks subtrees in parallel and copies
                            // leaf data into the output buffer.
                            using E = det_agg_element_type;
                            ctx.current_task->det_aggregate_view = nullptr;
                            aggregate_cascade_finalize<E, TaskPathType, TaskIndex + 1,
                                                       InitialArgsTuple,
                                                       std::decay_t<decltype(current_args)>,
                                                       std::remove_reference_t<decltype(*ctx.executor)>>(
                                view, meta_for_return, task_path_ptr, ctx.executor, current_args,
                                this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                this->parent_reducer_ptr, ctx.is_first,
                                meta_for_return->guaranteed_first, ctx.round);
                        } else {
                            using E_local = det_agg_element_type;
                            auto* meta = meta_for_return;
                            const uint64_t n = view->slot_count();

                            if constexpr (det_agg_is_vec) {
                                // Phase 2: slots hold LeafContrib<E>{ptr,count}
                                // and total output length is the sum of counts.
                                // Dispatch the parallel scan+tile pipeline in
                                // agg_phase2_join.cuh — single-block prefix
                                // scan over counts, then multi-block gather +
                                // per-leaf free. Replaces a single-thread loop
                                // that took ~59 s for 100 M elements at the
                                // baseline.
                                ctx.current_task->det_aggregate_view = nullptr;
                                aggregate_phase2_finalize<E_local, TaskPathType, TaskIndex + 1,
                                                          InitialArgsTuple,
                                                          std::decay_t<decltype(current_args)>,
                                                          std::remove_reference_t<decltype(*ctx.executor)>>(
                                    view, meta, task_path_ptr, ctx.executor, current_args,
                                    this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                    this->parent_reducer_ptr,
                                    meta->guaranteed_first, ctx.round);
                            } else {
                                // Phase 1 scalar: slots ARE the contiguous
                                // E_local[]. Zero-copy — hand view->slots()
                                // directly as the result buffer and let the
                                // view back the allocation. Skips a 25 M-iter
                                // single-threaded memcpy that was the actual
                                // bottleneck on ForEach24M (slot type ==
                                // element type, so reinterpret is sound).
                                det_agg_slot_type* slots = view->slots();
                                E_local* result_buf = (n > 0)
                                    ? reinterpret_cast<E_local*>(slots)
                                    : nullptr;
                                const uint64_t total = n;
                                // Don't free view: it's now the storage
                                // backing result_buf. Reclaimed at executor
                                // teardown via the framework allocation
                                // registry, same as Phase 3's out_buf.
                                ctx.current_task->det_aggregate_view = nullptr;

                                void* rm = andes::global_malloc(sizeof(DetAggResult<E_local>));
                                andes_assert(rm != nullptr,
                                             "DETERMINISTIC_AGGREGATE: DetAggResult alloc failed\n");
                                auto* vec = new (rm) DetAggResult<E_local>{result_buf, total};
                                meta->vector = vec;
                                __threadfence();

                                auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                                    make_arg_pack(vec),
                                    this->reducer_ptr,
                                    this->future_ptr,
                                    this->carry_ptr,
                                    this->parent_reducer_ptr,
                                    meta->guaranteed_first);
                                andes_assert(next_task != nullptr,
                                             "DETERMINISTIC_AGGREGATE: failed to allocate EXTRACT_AGGREGATE_RESULT continuation\n");
                                next_task->det_view_array    = nullptr;
                                next_task->det_view_slot_idx = 0;
                                next_task->det_subtask_count = 0;
                                next_task->det_subtask_chain = nullptr;
                                next_task->det_aggregate_view = nullptr;
                                ctx.executor->defer(next_task);
                            }
                        }
                    }
                }
                ctx.filter_passed = false;
                DetAggResult<det_agg_element_type>* vec_for_return = nullptr;
                if (meta_for_return != nullptr) {
                    vec_for_return = meta_for_return->vector;
                }
                return make_arg_pack(vec_for_return);
            }
            else if constexpr (holder.operation == operator_type::AGGREGATE) {
                // AGGREGATE must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "AGGREGATE must be the last operation in a fused group");

                // Monadic skip detection: single Maybe-shape arg → unwrap on
                // present, skip on empty. Constrained to scalar-returning
                // lambdas in this phase (LocalVector returns would allocate
                // a vec for the empty input and push spurious values into
                // the aggregate; the workaround is .unwrap_present().aggregate()).
                using args_tuple_for_agg = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_aggregate =
                    args_tuple_for_agg::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<args_tuple_for_agg>;

                bool agg_present = true;
                if constexpr (monadic_aggregate) {
                    auto const& maybe_first = current_args.template get<0>();
                    agg_present = maybe_first.has_value();
                }

                // Get the lambda result. On the monadic path we unwrap *m
                // when present; on empty we skip the lambda invocation
                // entirely by computing a default value of the result type
                // and gating the actual push below on `agg_present`.
                auto result = [&]() {
                    if constexpr (monadic_aggregate) {
                        auto const& m = current_args.template get<0>();
                        using inner_t = typename ::andes::monad_traits<
                            std::remove_cv_t<std::remove_reference_t<decltype(m)>>>::value_type;
                        if (m.has_value()) {
                            auto pack = make_arg_pack(*m);
                            return pack.apply_with_context(holder.lambda, ctx);
                        } else {
                            // Default-constructed inner_t. Used only to give
                            // the lambda *something* type-stable to return —
                            // the actual value is discarded (agg_present=false
                            // gates the push below). Constrains monadic
                            // aggregate to lambdas that don't have meaningful
                            // side effects on the default value.
                            auto pack = make_arg_pack(inner_t{});
                            return pack.apply_with_context(holder.lambda, ctx);
                        }
                    } else {
                        return current_args.apply_with_context(holder.lambda, ctx);
                    }
                }();
                using result_type = std::decay_t<decltype(result)>;

                if constexpr (monadic_aggregate) {
                    static_assert(!is_local_vector_ptr<result_type>::value
                                  && !is_local_vector<result_type>::value,
                        "Monadic aggregate (single Maybe-shape arg) currently "
                        "supports only scalar-returning aggregate lambdas. For "
                        "LocalVector-returning aggregates on a monadic flow, "
                        "use .unwrap_present().aggregate(...) explicitly.");
                }
                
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
                    if (agg_present) {
                        vec->push_back(result);
                    }
                    // Always participate in try_finalize so the framework's
                    // task-completion accounting stays consistent even when
                    // monadic-empty tasks contribute nothing.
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

                // Monadic skip detection (same shape as AGGREGATE): single
                // Maybe-arg → unwrap on present, skip the hash-table insert
                // on empty. Constrained to single-KV-pair lambdas (not the
                // LocalVector cooperative path).
                using args_tuple_for_abk = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_abk =
                    args_tuple_for_abk::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<args_tuple_for_abk>;

                bool abk_present = true;
                if constexpr (monadic_abk) {
                    auto const& maybe_first = current_args.template get<0>();
                    abk_present = maybe_first.has_value();
                }

                // Compute the lambda result with monadic-aware dispatch.
                auto result = [&]() {
                    if constexpr (monadic_abk) {
                        auto const& m = current_args.template get<0>();
                        using inner_t = typename ::andes::monad_traits<
                            std::remove_cv_t<std::remove_reference_t<decltype(m)>>>::value_type;
                        if (m.has_value()) {
                            auto pack = make_arg_pack(*m);
                            return pack.apply_with_context(holder.lambda, ctx);
                        } else {
                            // Default inner_t — value is discarded (abk_present
                            // gates the hash-table insert below). Lambda must
                            // be side-effect-free on the default value.
                            auto pack = make_arg_pack(inner_t{});
                            return pack.apply_with_context(holder.lambda, ctx);
                        }
                    } else {
                        return current_args.apply_with_context(holder.lambda, ctx);
                    }
                }();
                using result_type = std::decay_t<decltype(result)>;

                if constexpr (monadic_abk) {
                    static_assert(!is_local_vector_ptr<result_type>::value,
                        "Monadic aggregate_by_key (single Maybe-shape arg) "
                        "currently supports only single-KV-pair lambdas. For "
                        "LocalVector-returning aggregate_by_key on a monadic "
                        "flow, use .unwrap_present().aggregate_by_key(...) "
                        "explicitly.");
                }
                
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
                        finalize_aggregate_by_key(meta, ctx);
                    }
                    ctx.filter_passed = false;

                    return make_arg_pack(meta->get_table());
                } else {
                    // Single key-value pair insertion
                    using key_type = std::decay_t<decltype(std::declval<result_type>().template get<0>())>;
                    using value_type = std::decay_t<decltype(std::declval<result_type>().template get<1>())>;

                    auto* meta = reinterpret_cast<AggregateByKeyMetadata<key_type, value_type>*>(ctx.current_task->reducer_ptr);

                    if (abk_present) {
                        auto key = result.template get<0>();
                        auto value = result.template get<1>();
                        meta->get_table()->insert_or_append(key, value);
                    }

                    // Only one thread spawns continuation. Even monadic-empty
                    // tasks call try_finalize so the framework's task-counter
                    // stays consistent.
                    bool should_finalize = meta->guaranteed_first ? ctx.is_first : meta->try_finalize(this->n_threads_in_task);
                    if (should_finalize) {
                        finalize_aggregate_by_key(meta, ctx);
                    }
                    ctx.filter_passed = false;

                    return make_arg_pack(meta->get_table());
                }
            }
            else if constexpr (holder.operation == operator_type::CLOSE) {
                // CLOSE must be the last operation in its fused group
                static_assert(Index + 1 >= num_holders,
                             "CLOSE must be the last operation in a fused group");

                // Monadic-aware: when parent delivers a single Maybe-arg,
                // empty tasks don't participate in finalize (they neither
                // try_finalize nor write the stored value); present tasks
                // unwrap to T and run the normal single-winner barrier with
                // the inner value. If ALL tasks happen to be empty the
                // CloseMetadata never finalizes — the framework's existing
                // reducer-decrement-to-zero machinery propagates the
                // skipped state up the chain.
                using parent_args_tuple_close = typename std::decay_t<CurrentArgPack>::as_tuple_type;
                constexpr bool monadic_close_v =
                    parent_args_tuple_close::size() == 1
                    && ::andes::cuda_tuple_first_is_monadic_v<parent_args_tuple_close>;

                if constexpr (monadic_close_v) {
                    // Stored type unchanged (CloseMetadata was allocated by
                    // BUILD_METADATA against the parent's input type, which
                    // is Maybe<T>). Empty tasks bail before try_finalize so
                    // they can't win; present tasks compete normally and the
                    // winner stores its still-Maybe-wrapped args.
                    auto const& maybe_first = current_args.template get<0>();
                    using stored_type = std::decay_t<decltype(current_args)>;
                    auto* meta = reinterpret_cast<CloseMetadata<stored_type>*>(ctx.current_task->reducer_ptr);
                    if (meta == nullptr) { ctx.filter_passed = false; return current_args; }   // no-consumer close (BUILD_METADATA)

                    if (!maybe_first.has_value()) {
                        ctx.filter_passed = false;
                        ctx.was_skipped = true;
                        return meta->get_stored_value();
                    }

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
                            true   // the close's one continuation is its first task
                        );
                        andes_assert(next_task != nullptr, "global_malloc returned nullptr for CLOSE monadic continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                        ctx.executor->defer(next_task);
                    }
                    ctx.filter_passed = false;
                    return meta->get_stored_value();
                } else {

                //printf("CLOSE: tid=%llu executing\n", ctx.get_task_id());

                // Get metadata with stored value type
                using stored_type = std::decay_t<decltype(current_args)>;
                auto* meta = reinterpret_cast<CloseMetadata<stored_type>*>(ctx.current_task->reducer_ptr);
                if (meta == nullptr) {
                    // BUILD_METADATA built none. Either nothing consumes the close (its
                    // continuation is the flow's terminal lone CLOSE_PASSTHROUGH) -> drop;
                    // or a metadata-free close (ANDES_CLOSE_ELIDE_META): statically
                    // filter-free with one spawning task, so logical task 0 is the
                    // first surviving task and forwards.
                    // Null metadata alone does NOT mean "no consumer": an elided close
                    // whose continuation is the terminal passthrough must still deliver
                    // to the flow's future / parent reducer / carry. Drop only when
                    // none exists (the close_has_no_consumer case of BUILD_METADATA).
                    using TPc = std::remove_reference_t<TaskPathType>;
                    if constexpr (TaskIndex + 1 < TPc::task_count) {
                        const bool has_consumer = !next_is_terminal_passthrough ||
                            this->future_ptr != nullptr || this->parent_reducer_ptr != nullptr ||
                            this->carry_ptr != nullptr;
                        if (has_consumer && ctx.my_tid == 0 && ctx.block_id == 0) {
                            auto* next_task = task_path_ptr->template createNextTask<TaskIndex + 1, InitialArgsTuple>(
                                current_args, this->reducer_ptr, this->future_ptr, this->carry_ptr,
                                this->parent_reducer_ptr, true);
                            andes_assert(next_task != nullptr, "global_malloc returned nullptr for metadata-free CLOSE continuation (TaskIndex=", TaskIndex, ")\n");
                            ctx.executor->defer(next_task);
                        }
                    }
                    ctx.filter_passed = false;
                    return current_args;
                }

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
                        true   // the close's one continuation is its first task (guaranteed_first closes downstream)
                    );
                    andes_assert(next_task != nullptr, "global_malloc returned nullptr for CLOSE continuation (TaskIndex=", TaskIndex, "); allocator likely exhausted\n");
                    ctx.executor->defer(next_task);
                }
                ctx.filter_passed = false;

                return meta->get_stored_value();
                }  // end else (non-monadic)
            }
            else if constexpr (holder.operation == operator_type::EXTRACT_REDUCER_RESULT) {
                // Extract result from reducer
                auto result = apply_holder(holder, current_args, ctx);
                auto result_pack = tuple_to_argpack(result);
                return execute_chain<Index + 1>(result_pack, ctx);
            }
            else if constexpr (holder.operation == operator_type::EXTRACT_AGGREGATE_RESULT) {
                // Mirror of aggregate_passthrough_holder: DETERMINISTIC_AGGREGATE
                // already handed the assembled vector pointer to this
                // continuation as `current_args[0]`. All this holder does is
                // release the metadata block (and any chained metadata) and
                // forward the args unchanged so the next holder downstream
                // sees `ConcurrentVector<T>*` as its first argument.
                //
                // Element type T is not needed at this site — the metadata's
                // `release_resources()` virtual handles the typed cleanup
                // (the per-T DeterministicAggregateMetadata may override it
                // later for Phase 2/3 when there's per-leaf state to free).
                auto* meta_base = ctx.current_task->reducer_ptr;
                if (meta_base != nullptr) {
                    auto* chained = meta_base->chained_free_ptr;
                    ctx.current_task->reducer_ptr = nullptr;
                    meta_base->release_resources();
                    andes::global_free(meta_base);
                    if (chained != nullptr) {
                        chained->release_resources();
                        andes::global_free(chained);
                    }
                }
                return execute_chain<Index + 1>(current_args, ctx);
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
            // Monadic TRANSFORM lift dispatch: route through holder's
            // operator() (delegates to apply()) so the unwrap/call/rewrap
            // path in lambda_holder runs. Single-arg only; multi-arg
            // monadic flows are out of Phase 1 scope.
            using args_tuple = typename std::decay_t<CurrentArgPack>::as_tuple_type;
            constexpr bool monadic_single =
                args_tuple::size() == 1
                && ::andes::cuda_tuple_first_is_monadic_v<args_tuple>;
            if constexpr (monadic_single
                          && (Holder::operation == operator_type::TRANSFORM
                              || Holder::operation == operator_type::FILTER
                              || Holder::operation == operator_type::FOR_EACH
                              || Holder::operation == operator_type::RECURSE)) {
                // Route through holder operator() so lambda_holder::apply
                // can perform the monadic lift dispatch (transform: wrap
                // each result in M; filter: empty-or-pred-false → drop).
                return args.apply_with_context(holder, ctx);
            } else {
                // Default path: call the user lambda directly.
                return args.apply_with_context(holder.lambda, ctx);
            }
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
    
    // Helper to unpack tuple args for SUBFLOW. When the parent chain delivers
    // a single monadic arg (e.g. Maybe<T>), the subflow runs against the
    // unwrapped value type (T) — the inner flow is "fresh" with respect to
    // the parent's monadic context, per the design doc. The unwrap happens
    // both here at trace time and in the SUBFLOW execute_chain branch at
    // runtime.
    template<typename ArgsTuple>
    struct ExtractArgsForSubflow;

    template<typename... ArgTypes>
    struct ExtractArgsForSubflow<CudaTuple<ArgTypes...>> {
    private:
        // Unwrap a single arg if it's monadic; otherwise passthrough.
        template<typename T, bool = ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<T>>>>
        struct MaybeUnwrap { using type = T; };
        template<typename T>
        struct MaybeUnwrap<T, true> {
            using type = typename ::andes::monad_traits<
                std::remove_cv_t<std::remove_reference_t<T>>>::value_type;
        };

        static constexpr bool single_monadic_arg =
            sizeof...(ArgTypes) == 1
            && (... && ::andes::is_monadic_v<
                std::remove_cv_t<std::remove_reference_t<ArgTypes>>>);

        // Forwarding helper to splat tuple args back into ComputeHolderOutput.
        template<typename Holder, typename Context, typename Tup>
        struct Apply;
        template<typename Holder, typename Context, typename... Ts>
        struct Apply<Holder, Context, CudaTuple<Ts...>> {
            using type = typename ComputeHolderOutput<Holder, Context, Ts...>::type;
        };

        using EffectiveTup = std::conditional_t<
            single_monadic_arg,
            CudaTuple<typename MaybeUnwrap<ArgTypes>::type...>,
            CudaTuple<ArgTypes...>>;

    public:
        template<typename Holder, typename Context>
        using apply = typename Apply<Holder, Context, EffectiveTup>::type;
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
