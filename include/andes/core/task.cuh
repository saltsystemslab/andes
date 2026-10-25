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

// SFINAE: can reducer R drive the inline serial fold? The requirement is the
// UNIVERSAL runtime reducer interface the executor itself uses — an instance
// get_result() plus a single-value operator()(ctx, E) — so BOTH flavours fold:
// the static-combine LambdaReducer family AND legacy atomic-accumulator structs
// (get_result()/operator() only, e.g. the hash-table SumReduceU32). SFINAE-safe:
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
template<typename H>
struct holder_fold_api<H, std::void_t<typename H::lambda_type>>
    : std::bool_constant<H::operation == operator_type::REDUCE &&
                         reducer_fold_api<typename H::lambda_type>::value> {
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

// Lightweight context for typed kernels — minimal register footprint.
// Templated on the executor type so we can expose defer_free without a vtable
// indirection: typed kernels already carry the executor pointer as a kernel
// argument, so storing one extra pointer in LightCtx is the cheapest possible
// way to forward defer_free to the per-executor queue.
template<uint32_t BS, typename ExecutorType = void>
struct LightCtx {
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

    __device__ uint64_t get_task_id() const { return tid; }
    __device__ uint64_t get_tid() const { return tid; }
    __device__ uint32_t get_block_rank() const { return block_rank_val; }

    // Single-dim coords for the typed-kernel path. The typed kernel is only
    // dispatched for fused groups whose for_each producer flattens its DIMS<N>
    // input into a logical_tid index, so returning DIMS<1>{tid} matches what
    // TaskPathContext::get_coords() would yield for the common case. Multi-dim
    // for_each fan-outs go through the heavy FlowTask::run path, where the
    // TaskPathContext::get_coords() variant unpacks the per-task DIMS<N>.
    __device__ auto get_coords() const { return DIMS<1>{tid}; }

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
    __device__ void* smem_alloc_block(uint32_t n_bytes) {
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
        // semantics.
        bool alive = true;
        auto result = run_holder_chain_filtered<0, run_count>(
            kargs.holder_chain, ctx, local_args, alive);
        if (alive) {
            if constexpr (last_is_close) {
                if (block_rank == 0 && close_dest != nullptr) {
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
    ANDES_FPROF_SPAN(C_TYPED);
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS, ExecutorType>;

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
    ANDES_FPROF_SPAN(C_TYPED);
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS, ExecutorType>;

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
    run_typed_close_task<KArgs, ExecutorType>(
        kargs, ctx, kargs.args, logical_tid, block_rank, close_dest);
#ifdef ANDES_STATS
    if (threadIdx.x == 0)
        executor->stats_mark_typed_run(ExecutorType::TYPED_KIND_CLOSE_BLOCKWISE,
                                       blockDim.x, alloc_cap, allocator.was_used(),
                                       clock64() - _andes_t0);
#endif
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_reduce_kernel(KArgs kargs, ExecutorType* executor, uint64_t n_logical_tasks, uint32_t n_blocks_launched) {
    ANDES_FPROF_SPAN(C_TYPED);
    using HCT = typename KArgs::holder_chain_type_alias;
    constexpr size_t N_HOLDERS = HCT::num_holders;
    using reducer_wrapper_type = typename HCT::template holder_at<N_HOLDERS - 1>::lambda_type;
    using value_type = typename reducer_wrapper_type::value_type;
    constexpr uint32_t BS = KArgs::block_size;
    using LCtx = LightCtx<BS, ExecutorType>;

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
        // (Ablation: ANDES_FAST_REDUCE gates the typed reduce kernel, ANDES_DEVIRT
        // the vtable-free typed CLOSE kernel — see task_base.cuh.)
        if constexpr ((has_fast_reduce && ANDES_FAST_REDUCE) || (has_close_ending && ANDES_DEVIRT)) {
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
            return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
                return ((is_typed_kernel_middle_op(
                    HolderChainType::template holder_at<Is>::operation)) && ...);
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
#ifdef ANDES_STATS
            executor->stats_record_typed_kernel(executor_type::TYPED_KIND_REDUCE,
                &typed_reduce_kernel<KArgs, executor_type>, block_sz, total_smem);
#endif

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
                typed_run_kernel<KArgs, executor_type><<<capped_blocks, block_sz, eff_smem, cudaStreamFireAndForget>>>(
                    kargs, executor, n_logical_tasks, close_dest);
#ifdef ANDES_STATS
                executor->stats_record_typed_kernel(executor_type::TYPED_KIND_CLOSE_GRIDSTRIDE,
                    &typed_run_kernel<KArgs, executor_type>, block_sz, eff_smem);
#endif
            }
            ANDES_STATS_INC(stats_cdp_launches);
            ANDES_FPROF_COUNT(K_TYPED_LAUNCH);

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
                        typename TPCleanT::template RecurseContext<FlowTaskCleanT> rctx{ctx};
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
                        auto r = apply_holder(holder, current_args, rctx);
                        // A node that folded carries its subtree value; fold it
                        // in and force the contribution (override kill_task).
                        if constexpr (_RRI_disp::has_reduce) {
                            if (rctx._did_fold) {
                                r = andes::fold_into_result<typename _RRI_disp::R>(r, rctx._fold_acc);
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
                                ctx.executor->smem_bytes);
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
                            ctx.executor->smem_bytes);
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
                                ctx.executor->smem_bytes);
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
                            ctx.executor->smem_bytes);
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

                // Set executor on subflow TaskPath
                subflow_taskpath->set_executor(ctx.executor, ctx.round);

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
                    
                    // Allocate CloseMetadata
                    void* close_meta_mem = andes::global_malloc(sizeof(CloseMetadata<close_stored_type>));
                    auto* close_meta = new(close_meta_mem) CloseMetadata<close_stored_type>();
                    close_meta->guaranteed_first = holder.guaranteed_first;
                    ctx.current_task->reducer_ptr = close_meta;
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
                            ctx.is_first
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
