// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file task_path.cuh
 * @brief Task execution paths and context for flow operations
 * 
 * Provides TaskPath which manages execution context, coordinates, and
 * cooperative groups for flow operations. Handles thread mapping and
 * metadata access during execution.
 */

#ifndef andes_TASK_PATH_CUH
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/pack_element.cuh>
#include <array>
#define andes_TASK_PATH_CUH

#include <andes/core/task_path_base.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/task.cuh>
#include <andes/core/recurse_task.cuh>
#include <andes/core/metadata_segments.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/dims.cuh>
#include <andes/core/serial_fold.cuh>   // SerialFoldCtx / serial_eval (Lever B recurse fold)
#include <andes/utils/coro.cuh>          // coro_state (coroutine subtasks never fold)
#include <cooperative_groups.h>
#include <andes/utils/dims.cuh>
#include <stdexcept>
#include <string>

/// Trace-print macro. Opt-in even under ANDES_DEBUG (see flow.cuh's
/// definition for rationale — these prints fire from hot paths and a
/// 200 k-iter stress test produces millions of lines without the gate).
/// Guarded against redefinition because both this header and flow.cuh
/// must define it identically for any TU that includes both.
#ifndef ANDES_DEBUG_PRINT
#if defined(ANDES_DEBUG) && defined(ANDES_DEBUG_PRINT_FUSION)
#define ANDES_DEBUG_PRINT(...) printf(__VA_ARGS__)
#else
#define ANDES_DEBUG_PRINT(...) ((void)0)
#endif
#endif

namespace andes {

/**
 * @brief Extract dimension count from FOR_EACH holder
 * 
 * @tparam Holder Holder type to extract from
 */
template<typename Holder>
struct GetForEachNDims {
    static constexpr uint32_t value = 1;  ///< Default dimension count
};

template<typename LambdaType, size_t MetadataSlot, uint32_t BlockSize, bool MayBeEmpty, bool MaySmemAlloc>
struct GetForEachNDims<for_each_holder<LambdaType, MetadataSlot, BlockSize, MayBeEmpty, MaySmemAlloc>> {
    static constexpr uint32_t value = 2;  ///< TODO: extract from lambda return type
};

/**
 * @brief Compute dimension count for task based on previous segment
 * 
 * @tparam FusedGroupsType Fused operation groups
 * @tparam TaskIndex Index of current task
 */
template<typename FusedGroupsType, size_t TaskIndex>
struct ComputeTaskNDims {
    template<size_t Idx, typename = void>
    struct Helper {
        static constexpr uint32_t value = 1;
    };
    
    template<size_t Idx>
    struct Helper<Idx, std::enable_if_t<(Idx > 0)>> {
        template<typename T> struct ExtractTypes;
        template<typename... Ts>
        struct ExtractTypes<CudaTuple<Ts...>> {
            using tuple_type = std::tuple<Ts...>;
        };
        
        using FusedTuple = typename ExtractTypes<FusedGroupsType>::tuple_type;
        using PrevGroup = typename andes::tuple_pack_element<Idx - 1, FusedTuple>::type;
        
        using PrevTuple = typename ExtractTypes<PrevGroup>::tuple_type;
        static constexpr size_t last_idx = PrevGroup::size() - 1;
        using LastHolder = typename andes::tuple_pack_element<last_idx, PrevTuple>::type;
        
        static constexpr uint32_t value = 
            (LastHolder::operation == operator_type::FOR_EACH) 
            ? GetForEachNDims<LastHolder>::value 
            : 1;
    };
    
    static constexpr uint32_t value = Helper<TaskIndex>::value;
};

// ---- Flow segment table ---------------------------------------------------
// Long Flows chains are split into segments of ANDES_FLOW_SEGMENT fused groups.
// Within a segment, a stage creates the next stage directly (as before). At a
// segment boundary, it calls a typed creator through this per-(TaskPath,
// InitialArgsTuple) table instead of naming the next stage's creator. nvcc's
// front end instantiates referenced device functions eagerly, so a direct
// reference chain nests one level per stage and hits the instantiation-depth
// limit; through the table the nesting is bounded by the segment length, and
// ptxas only sees one indirect target per segment. The root task creation fills
// the table (one pack expansion over the segment starts).
//
// The table is a function-local static, not a __device__ variable template: nvcc
// registers every namespace-scope __device__ variable with the host runtime, and
// its host stub cannot spell a template argument that contains an extended
// __device__ lambda's closure type (it emits `::`), so any long flow with a
// [] __device__ lambda failed to compile. A function-scope static is device-only.
#ifndef ANDES_FLOW_SEGMENT
#define ANDES_FLOW_SEGMENT 8
#endif
template<typename TP, typename IAT>
__device__ void** andes_flow_segment_table() {
    static void* table[TP::segment_count > 0 ? TP::segment_count : 1];
    return table;
}

// Anonymous namespace: gives each TU a unique kernel symbol so
// compute-sanitizer doesn't flag "Duplicate entry kernels".
namespace {

// Helper kernel to allocate and construct TaskPath using global allocator
template<typename TaskPathType, typename InjectedChainType>
__global__ void allocate_and_construct_taskpath_kernel(TaskPathType** out_ptr, InjectedChainType injected) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        void* mem = andes::global_malloc(sizeof(TaskPathType));
        if (mem != nullptr) {
            *out_ptr = new(mem) TaskPathType(injected);
            // Not registered with the framework registry: host-built TaskPaths
            // belong to their FinalizedFlow*/parent and must survive later
            // finalize()s (copy_to_device drains the registry, which would free
            // every earlier flow's TaskPath while it is still in use). They live
            // until the allocator is torn down. Runtime (device-side) TaskPaths
            // and futures stay registered and are reclaimed by the drain.
        } else {
            *out_ptr = nullptr;
        }
    }
}

} // anonymous namespace

// DeclaredSmem default is declared on the forward decl in flow.cuh (once).
template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem>
class TaskPath : public TaskPathBase {
public:
    using flow_type = FlowType;  // Expose for type computation
    using executor_type = ExecutorType;
    // Per-flow declared dynamic-smem size (from `.smem<N>()`); flow_smem_unset
    // means "use the executor's runtime smem_bytes". Read at the typed-kernel
    // launch site (FlowTask::launch_custom_kernel) and inside the typed kernels
    // (via KArgs::task_path_type) to size both the launch reservation and the
    // smem_allocator capacity. See holder_chain.cuh::flow_smem_unset.
    static constexpr uint32_t declared_smem = DeclaredSmem;
    using flow_chain_type = decltype(std::declval<FlowType>().to_chain());
    using injected_chain_type = typename ApplyMetadataInjectionToTuple<flow_chain_type>::type;
    using fused_groups_type = decltype(fusion(std::declval<injected_chain_type>()));
    static constexpr size_t task_count = fused_groups_type::size();
    static constexpr size_t num_metadata_slots = ApplyMetadataInjectionToTuple<flow_chain_type>::num_metadata_slots;

    // True when Group 0 can be safely executed by a single thread inline at submission
    // time.  Both conditions must hold:
    //   1. The first holder's block_size == 1 — Group 0 requires no thread cooperation,
    //      so running it with (tid=0, block_id=0) is correct.
    //   2. The last holder is FOR_EACH — the inline run is meaningful because it will
    //      directly enqueue Group 1 with the correct n_threads_in_task, eliminating
    //      the round-0 dispatch kernel entirely.
    static constexpr bool first_group_ends_with_for_each = [] {
        using Group0 = std::decay_t<decltype(std::declval<fused_groups_type>().template get<0>())>;
        constexpr size_t last_idx = Group0::size() - 1;
        using LastHolder = std::decay_t<decltype(std::declval<Group0>().template get<last_idx>())>;
        return LastHolder::operation == operator_type::FOR_EACH;
    }();

    // block_size the inline run must launch with — Group 0's first holder's
    // block_size (== what createNextTask gives the group's FlowTask, so the
    // inline run mirrors process_tasks_kernel's dispatch for one logical task).
    // With metadata inheriting the segment block (metadata_segments.cuh), a
    // leading BUILD_METADATA carries the group's block, so this is correct even
    // for reduce-ending groups like .transform().block<256>().for_each().reduce().
    static constexpr uint32_t first_group_block_size = [] {
        using Group0 = std::decay_t<decltype(std::declval<fused_groups_type>().template get<0>())>;
        using FirstHolder = std::decay_t<decltype(std::declval<Group0>().template get<0>())>;
        return FirstHolder::block_size;
    }();

private:
    // Per-holder inline-safety check.  A Group 0 holder is inline-safe iff:
    //   (a) its operation is in the inline-safe whitelist (BUILD_METADATA, which
    //       allocates via global_malloc not ctx.allocate; or FOR_EACH, whose
    //       lambda is the user-supplied entry point), AND
    //   (b) its block_size == 1, so running the whole group with a single thread
    //       (tid=0, block_id=0) is correct, AND
    //   (c) for FOR_EACH specifically, the holder is NOT marked may_smem_alloc.
    //       This is the user-facing opt-out tag declared on for_each_holder; a
    //       lambda that calls ctx.allocate() must be authored as
    //       `for_each(for_each_builder(lambda).may_smem_alloc())` so that the
    //       inline path falls back to the executor's full-size smem region.
    //
    // The may_smem_alloc check is conditional because lambda_holder (produced
    // when a user chains .block<N>() onto a for_each) does not carry the field.
    // Such holders are already rejected by the block_size == 1 gate when N > 1
    // and otherwise behave as opting in to the inline path with the default
    // "lambda does not allocate" assumption — preserving existing behavior.
    template<typename Holder>
    static constexpr bool holder_is_inline_safe() {
        using H = std::decay_t<Holder>;
        if constexpr (H::operation == operator_type::BUILD_METADATA) {
            return true;
        } else if constexpr (H::operation == operator_type::FOR_EACH) {
            // may_smem_alloc still opts out (its lambda wants the executor's
            // full-size smem region). block_size is no longer gated: the inline
            // run launches first_group_block_size threads (see
            // submit_with_future_kernel) so a block>1 for_each runs correctly.
            if constexpr (requires { H::may_smem_alloc; }) {
                return !H::may_smem_alloc;
            } else {
                return true;
            }
        } else if constexpr (H::operation == operator_type::TRANSFORM ||
                             H::operation == operator_type::FILTER) {
            // Transforms/filters in the Group 0 prefix run inline at submit. The
            // inline path boots a real executor-sized smem allocator with the
            // block-cooperative (syncing) ctor, so a block>1 setup op that calls
            // ctx.allocate() is safe. block_size is constrained only by the
            // group-uniform check in first_group_inline_safe below.
            return true;
        } else {
            return false;
        }
    }

    // All Group 0 holders share the same block_size.  createNextTask launches
    // the whole fused group at holder-0's block_size, so a group with mixed
    // block sizes would run some holders at the wrong width — those must NOT be
    // inlined (they fall back to the regular round).  This is also what keeps
    // genuinely mixed-block groups (e.g. transform.block<4>().for_each at
    // block 1) off the inline path.
    template<typename Group, size_t... Is>
    static constexpr bool group_block_uniform(std::index_sequence<Is...>) {
        using First = std::decay_t<decltype(std::declval<Group>().template get<0>())>;
        return ((std::decay_t<decltype(std::declval<Group>().template get<Is>())>::block_size
                 == First::block_size) && ...);
    }

    template<typename Group, size_t... Is>
    static constexpr bool group_holders_inline_safe(std::index_sequence<Is...>) {
        return (holder_is_inline_safe<decltype(std::declval<Group>().template get<Is>())>() && ...);
    }

public:
    // Stricter trait used at the inline call sites: Group 0 is safe to execute
    // by a single thread inline only when none of its holders may call
    // ctx.allocate() and every holder runs at block_size == 1.  We can't
    // introspect user lambdas in general, so we whitelist the operations known
    // not to allocate from ctx.shared_allocator:
    //   - BUILD_METADATA: injected, allocates metadata via global_malloc.
    //   - FOR_EACH: terminal — its lambda returns DIMS<N> and is assumed not to
    //     call ctx.allocate().  Users whose for_each lambda DOES need smem
    //     allocation must opt out with for_each_builder::may_smem_alloc(); the
    //     holder_is_inline_safe check above gates on that tag.
    // The inline buffer used by submit_with_future_kernel and flow::submit is
    // 64 B (48 B usable), enough for the smem_allocator header plus a small
    // scratch.  Anything beyond that must opt out via .may_smem_alloc().
    // When this trait is false we fall back to the original submit-or-defer
    // path, which uses the full executor-sized smem and the executor-launched
    // block width.
    static constexpr bool first_group_inline_safe = [] {
        if constexpr (!first_group_ends_with_for_each) {
            return false;
        } else {
            using Group0 = std::decay_t<decltype(std::declval<fused_groups_type>().template get<0>())>;
            return group_holders_inline_safe<Group0>(
                       std::make_index_sequence<Group0::size()>{})
                && group_block_uniform<Group0>(
                       std::make_index_sequence<Group0::size()>{});
        }
    }();

    // Public form of the Group-0 block-uniformity check, exposed so the inline
    // launch sites (submit_with_future_kernel's <<<1, first_group_block_size>>>)
    // can static_assert that an inline-safe group really is block-uniform —
    // i.e. every Group-0 holder runs at first_group_block_size. first_group_-
    // inline_safe already ANDs this in, so the assert can't fire today; it's a
    // tripwire decoupling the launch-site contract from this definition, so any
    // future drift between "inline-safe" and "uniform" is a compile error.
    static constexpr bool first_group_block_uniform = [] {
        if constexpr (!first_group_ends_with_for_each) {
            return false;
        } else {
            using Group0 = std::decay_t<decltype(std::declval<fused_groups_type>().template get<0>())>;
            return group_block_uniform<Group0>(
                       std::make_index_sequence<Group0::size()>{});
        }
    }();

    // Seed-kernel inline path for a TERMINAL flow whose only group ends in a
    // WAVE: the handler just launches the iteration (logical task 0, block thread
    // 0, no ctx.allocate()), so the seed kernel runs it instead of paying a
    // controller round plus a generic process_tasks_kernel for one launch. With
    // no continuation, nothing is submitted after the seed, so no controller is
    // needed. (Monadic inputs are excluded at the seed: an empty Maybe submits a
    // skip task. Frontiers are excluded: their tasks can yield back.)
    static constexpr bool seed_inline_wave_safe = [] {
        using Group0 = std::decay_t<decltype(std::declval<fused_groups_type>().template get<0>())>;
        constexpr size_t last_idx = Group0::size() - 1;
        using LastHolder = std::decay_t<decltype(std::declval<Group0>().template get<last_idx>())>;
        if constexpr (task_count != 1 || LastHolder::operation != operator_type::WAVE) {
            return false;
        } else {
            return group_holders_inline_safe<Group0>(std::make_index_sequence<last_idx>{})
                && group_block_uniform<Group0>(std::make_index_sequence<Group0::size()>{});
        }
    }();

    // Store the original flow's holder chain type for type computation
    using original_holder_chain_type = typename FlowType::holder_chain_type;
    
    // Template to store initial input types - will be set when first task is created
    template<typename InitialArgsTuple>
    struct WithInitialArgs {
        // Ensure InitialArgsTuple is a CudaTuple
        template<typename T> struct is_cuda_tuple_check : std::false_type {};
        template<typename... Ts> struct is_cuda_tuple_check<CudaTuple<Ts...>> : std::true_type {};
        
        static_assert(is_cuda_tuple_check<InitialArgsTuple>::value,
                     "InitialArgsTuple must be a CudaTuple<...>, not a raw type or reference");
        
        using flow_type_pairs = typename DetermineOriginalArguments<original_holder_chain_type, DummyContext, 0, InitialArgsTuple>::type;
        
        // Type pairs for injected chain - used for carried_type lookup per fused group
        using injected_holder_chain = typename ConvertTupleToHolderChain<injected_chain_type>::type;
        using injected_type_pairs = typename DetermineOriginalArguments<injected_holder_chain, DummyContext, 0, InitialArgsTuple>::type;
#ifdef ANDES_LONGCHAIN_EQUIV_CHECK
        static_assert(std::is_same_v<flow_type_pairs, typename DetermineOriginalArgumentsLegacy<original_holder_chain_type, DummyContext, 0, InitialArgsTuple>::type>, "DetermineOriginalArguments mismatch (original chain)");
        static_assert(std::is_same_v<injected_type_pairs, typename DetermineOriginalArgumentsLegacy<injected_holder_chain, DummyContext, 0, InitialArgsTuple>::type>, "DetermineOriginalArguments mismatch (injected chain)");
#endif
    };

private:
    fused_groups_type fused_groups;
    size_t current_group = 0;
    ExecutorType* executor_ptr;
    uint32_t round;
    
public:
    // Accessor for fused groups
    __device__ auto& get_fused_groups() { return fused_groups; }
    

    // Host constructor - constructs injected tuple
    __host__ TaskPath(FlowType flow, ExecutorType* exec = nullptr, uint32_t r = 0) 
        : fused_groups(fusion(ConstructInjectedTuple<flow_chain_type, injected_chain_type>::construct(flow.to_chain()))),
          current_group(0), executor_ptr(exec), round(r) {}
    
    // Device constructor - takes pre-constructed (possibly transformed) injected tuple
    template<typename InjectedTupleType>
    __device__ TaskPath(InjectedTupleType injected, ExecutorType* exec = nullptr, uint32_t r = 0)
        : fused_groups(fusion(injected)),
          current_group(0), executor_ptr(exec), round(r) {
        // #ifdef __CUDA_ARCH__
        // printf("TaskPath created on device\n");
        
        // // Debug: print original chain BEFORE injection
        // auto original_chain = flow.to_chain();
        // printf("  Original chain has %lu holders BEFORE injection\n", original_chain.size());
        // print_chain_holders(original_chain, std::make_index_sequence<decltype(original_chain)::size()>{});
        
        // // Print injected chain (reconstruct it for debugging)
        // auto injected_chain = ConstructInjectedTuple<flow_chain_type, injected_chain_type>::construct(original_chain);
        // printf("  Injected chain has %lu holders AFTER injection\n", injected_chain.size());
        // print_chain_holders(injected_chain, std::make_index_sequence<decltype(injected_chain)::size()>{});
        
        // ANDES_DEBUG_PRINT("  After fusion: %lu fused groups\n", fused_groups.size());
        // #endif
    }
    
private:
    template<typename ChainType, size_t... Is>
    __device__ void print_chain_holders(const ChainType& chain, std::index_sequence<Is...>) {
        ((printf("    Holder[%lu]: operation=%s, fusable=%d\n", 
                 Is, 
                 operator_type_to_string(chain.template get<Is>().operation),
                 (int)chain.template get<Is>().fusable)), ...);
    }
    
public:
    
    __device__ void set_executor(ExecutorType* exec, uint32_t r) {
        executor_ptr = exec;
        round = r;
    }
    
    // Context for FlowTask execution
    template<typename FlowTaskType>
    struct TaskPathContext {
        using carried_type = CudaTuple<>;
        TaskPath* task_path;
        smem_allocator shared_allocator;
        ExecutorType* executor;
        uint32_t round;
        FlowTaskType* current_task;
        uint64_t my_tid;  // Thread-local tid for for_each
        uint32_t block_id;  // Block ID within task (0 to block_size-1)
        bool filter_passed;  // Thread-local filter state
        // True when the chain was rejected by a user FILTER specifically (not
        // just suppressed by SUBFLOW/WHILE_BODY/REDUCE etc. spawning their
        // own continuation). End-of-chain skip propagation gates on this so
        // it doesn't fire for legitimate "task spawned its own continuation"
        // patterns.
        bool was_skipped;
        bool is_first;       // True if this thread is the designated "first" (tid==0)
        bool in_recurse;     // True when executing inside a recurse functor
        // Lever B coarsening SATURATION width, seeded from the recurse holder's
        // compile-time `saturate` and propagated to spawned children. 0 = off.
        uint32_t recurse_saturate = 0;
        // Live recurse frontier (# concurrent recursive tasks in the current
        // round), read once when the body starts. ctx.subtask folds a child
        // inline once recurse_frontier >= recurse_saturate (the GPU is saturated,
        // so more parallelism buys nothing — run the subtree locally instead).
        uint64_t recurse_frontier = 0;
        // Runtime knee latch, read from the executor when NO manual .saturate<W>
        // is set (recurse_saturate==0). The executor sets it once per-round clocks
        // rise above the flat dispatch floor (auto-coarsening, no knob). Default
        // coarsening for recurse->reduce with zero user input.
        bool auto_saturated = false;
        // Per-tid hyperreducer subtask counter. ctx.subtask() increments this
        // and the downstream DETERMINISTIC_REDUCE op uses it to tell "no
        // subtasks" from "has subtasks — chain merge owes the subtree slot".
        // Lives on ctx rather than current_task because a single RecurseTask
        // is shared across multiple tids.
        uint32_t det_subtask_count = 0;
        // Per-tid SubtreeChain<T>*, allocated lazily by the first ctx.subtask
        // call in the body. Type-erased so TaskPathContext stays non-templated
        // on T. Propagated to the continuation FlowTask at body end.
        void*    det_subtask_chain = nullptr;

        static constexpr uint32_t block_size = FlowTaskType::block_size;

        // Lever B automatic fold: recurse->reduce detection reachable from this
        // context's FlowTaskType (void FlowTaskType, e.g. tracing, => no reduce).
        // Always compiled; the fold is gated at runtime by recurse_saturate!=0 and
        // at compile time by _RRI::has_reduce, so non-recurse->reduce flows carry
        // only a dummy int accumulator and no runtime cost.
        struct _NoReduce { static constexpr bool has_reduce = false; using E = int; using R = void; };
        template<typename FT, typename = void> struct rri_of { using type = _NoReduce; };
        // Require a REAL TaskPath (one exposing fused_groups_type), not just any
        // task_path_type: tracing / stub FlowTasks use `task_path_type = void`,
        // which satisfies void_t<task_path_type> but has no fused_groups_type —
        // gating on it directly routes those to _NoReduce (no fold).
        template<typename FT> struct rri_of<FT,
            std::void_t<typename FT::task_path_type::fused_groups_type>> {
            using type = RecurseReduceInfo<typename FT::task_path_type, FT::task_index + 1>;
        };
        using _RRI = typename rri_of<FlowTaskType>::type;
        // Close fold (recurse -> close, no reducer): see RecurseCloseInfo in
        // task.cuh and SerialCloseCtx in serial_fold.cuh. Compile-time false for
        // every flow that is not recurse.saturate*() -> close.
        template<typename FT, typename = void> struct rci_of { static constexpr bool value = false; };
        template<typename FT> struct rci_of<FT,
            std::void_t<typename FT::task_path_type::fused_groups_type>> {
            static constexpr bool value =
                RecurseCloseInfo<std::remove_reference_t<typename FT::task_path_type>, FT::task_index + 1>::has_close;
        };
        static constexpr bool _close_fold = rci_of<FlowTaskType>::value;
        // Close fold: this task already submitted the close arrival of a folded
        // node (later folded arrivals are redundant joins).
        bool _fold_arrived = false;
        typename _RRI::E _fold_acc{};   // subtree fold accumulator (identity-init in run)
        // True once this body folded ≥1 child inline. A folding node carries the
        // folded subtree sum and MUST contribute it, so we force filter_passed
        // true even if the user body called ctx.kill_task() (which internal
        // spawn nodes do so only their spawned children contribute).
        bool _did_fold = false;

        // Heartbeat promotion of folded recursion (ANDES_RECURSE_HEARTBEAT_NS,
        // 0 = off): a task that has been folding subtrees inline for one
        // heartbeat period switches to split mode, after which every child it
        // would still fold is spawned as a real task (see SerialFoldCtx). Checked
        // every 256 subtask calls; the period starts at the first check.
#if ANDES_RECURSE_HEARTBEAT_NS > 0
        uint32_t _hb_calls = 0;
        bool _hb_split = false;
        unsigned long long _hb_start = 0;
#endif
        __device__ bool heartbeat_split() {
#if ANDES_RECURSE_HEARTBEAT_NS > 0
            if (_hb_split) return true;
            if ((++_hb_calls & 255u) != 0u) return false;
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (_hb_start == 0ull) { _hb_start = now; return false; }
            if (now - _hb_start >= (unsigned long long)ANDES_RECURSE_HEARTBEAT_NS) {
                _hb_split = true;
                atomicAdd(&heartbeat_splits_total<0>, 1ull);
            }
            return _hb_split;
#else
            return false;
#endif
        }

        // Stop scope of this flow (utils/stop_token.cuh): set with set_stop_token
        // on the finalized flow, or inherited from the flow that launched this one.
        // stop_requested() is true once the scope or an enclosing one is stopped or
        // past its deadline; all of these are no-ops without a token.
        __device__ bool stop_requested() const { return stop_detail::is_stopped(task_path->stop_); }
        __device__ void request_stop() const { stop_detail::request(task_path->stop_); }
        __device__ stop_token get_stop_token() const { return stop_token{task_path->stop_}; }
        __device__ stop_reason get_stop_reason() const { return stop_token{task_path->stop_}.reason(); }

        __device__ void* allocate(uint32_t n_bytes) {
            return shared_allocator.allocate(n_bytes);
        }

        // Team-collective allocation (offset broadcast keeps the pointer shared-provable;
        // see smem_allocator::allocate(n, team)).
        template<typename Group>
        __device__ __forceinline__ void* allocate(uint32_t n_bytes, Group& team) {
            return shared_allocator.allocate(n_bytes, team);
        }

        // Block-cooperative scratch as a pointer with a COMPILE-TIME offset off
        // the extern __shared__ decl, so accesses lower to LDS/STS (shared) —
        // unlike allocate(), whose runtime bump offset forces generic LD/ST (see
        // LightCtx::smem_scratch). No atomic / team / shfl / __syncthreads; one
        // region for the whole block; valid on the base allocator (base_off==0).
        __device__ void* smem_scratch(uint32_t n_bytes) {
            uint32_t adj = shared_allocator.round_bytes_up(n_bytes);
            if (shared_allocator.capacity == 0u || adj > shared_allocator.capacity)
                smem_allocate_failed(n_bytes, adj, shared_allocator.capacity);
            extern __shared__ uint32_t __andes_dyn_smem[];
            return reinterpret_cast<char*>(__andes_dyn_smem) + 16;
        }

        // Block-cooperative bump allocation that stays shared (LDS/STS) for
        // multiple requests: re-derives the extern __shared__ base inline so nvcc
        // traces the shared origin through the runtime cursor. ALL block threads
        // must call it together; do NOT mix with allocate() (shared header cursor).
        // See LightCtx::smem_alloc_block.
        // Dep keeps the check (and its use of FlowTaskType) out of the class
        // until smem_alloc_block is actually called: TaskPathContext is also
        // instantiated with non-task types during flow type deduction.
        template<bool Dep = true>
        __device__ void* smem_alloc_block(uint32_t n_bytes) {
            static_assert(!Dep || FlowTaskType::block_size > 1, "ctx.smem_alloc_block() is block-cooperative (every thread of a .block<N>() task calls it together); a block-size-1 task has no block to cooperate with. Use ctx.allocate() (per-task) instead, or give the stage a .block<N>() with N > 1.");
            extern __shared__ uint32_t __andes_dyn_smem[];
            uint32_t adj = shared_allocator.round_bytes_up(n_bytes);
            if (threadIdx.x == 0) {
                uint32_t cur = __andes_dyn_smem[0];
                __andes_dyn_smem[1] = cur;
                __andes_dyn_smem[0] = cur + adj;
            }
            __syncthreads();
            uint32_t granted = __andes_dyn_smem[1];
            if (shared_allocator.capacity == 0u || granted + adj > shared_allocator.capacity + 16u)
                smem_allocate_failed(n_bytes, adj, shared_allocator.capacity);
            __syncthreads();
            return reinterpret_cast<char*>(__andes_dyn_smem) + granted;
        }

        // rounds_remaining: 0 (default) = free at end of current round;
        // 1 = end of next round; ... up to 15. See Executor::defer_free.
        template <typename T>
        __device__ void defer_free(T * allocation, uint32_t rounds_remaining = 0){
            executor->defer_free((void *) allocation, rounds_remaining);
        };

        // Task-scoped global-memory scratch. Allocates N elements of T from
        // Gallatin and registers the buffer for defer_free, so the allocation
        // is reclaimed at the end of the current round automatically. Returns
        // nullptr on allocator exhaustion (caller decides how to handle).
        //
        // Use this for per-task temporary buffers that are too large for the
        // smem bump allocator (ctx.allocate). Lifetime is "until end of this
        // round" — do NOT return the pointer to the next task in the chain.
        template <typename T>
        __device__ T* allocate_scratch(uint64_t n) {
            T* p = static_cast<T*>(andes::global_malloc(n * sizeof(T)));
            if (p != nullptr) {
                executor->defer_free(static_cast<void*>(p));
            }
            return p;
        }

        // Block-wide (task-team-wide) tree reduction. See
        // andes/utils/block_reduce.cuh for the contract. The Reducer type
        // must expose static identity()/combine(); commit() is unused.
        template <typename Reducer, typename T>
        __device__ T reduce_block(T value) {
            return ::andes::reduce_block<Reducer>(*this, value);
        }

        /// Block-wide inclusive prefix scan. See andes/utils/block_scan.cuh.
        template <typename Reducer, typename T>
        __device__ T scan_block(T value) {
            return ::andes::scan_block<Reducer>(*this, value);
        }

        /// Block-wide exclusive prefix scan. See andes/utils/block_scan.cuh.
        template <typename Reducer, typename T>
        __device__ T exclusive_scan_block(T value) {
            return ::andes::exclusive_scan_block<Reducer>(*this, value);
        }



        // Convenience accessor for user metadata (futures, etc)
        __device__ void* metadata() const {
            void* ptr = current_task->future_ptr;
            ANDES_DEBUG_PRINT("metadata() returning future_ptr=%p from task %p\n", ptr, current_task);
            return ptr;
        }
        
        template<typename... Args>
        __device__ void submit_next_task(ArgPack<Args...> results) {
            // Only block_id=0 should spawn the next task
            if (block_id != 0) return;

            auto* next = current_task->getNextTask(is_first, results);
            if (next != nullptr) {
                // Hyperreducer plumbing: the current task may sit inside a
                // DetView (top-level FOR_EACH allocated it, or a recurse body
                // received it via ctx.subtask). The next FlowTask in the
                // chain — typically the DETERMINISTIC_REDUCE task — needs
                // the same view + per-tid slot offset + subtask count to
                // write its contribution to the right slot.
                next->det_view_array      = current_task->det_view_array;
                next->det_aggregate_view  = current_task->det_aggregate_view;
                next->det_view_slot_idx   = current_task->det_view_slot_idx + my_tid * SLOTS_PER_CHILD;
                next->det_subtask_count   = det_subtask_count;
                next->det_subtask_chain   = det_subtask_chain;
                if constexpr (!std::is_same_v<ExecutorType, void>) {
                    executor->submit(next, round);
                }
            }
        }
        
        // Kill the current task — prevents downstream operations from running
        __device__ void kill_task() {
            filter_passed = false;
        }

    private:
        // Hyperreducer spawn-site setup, shared between the two subtask()
        // overloads. The body's subtask contributions are accumulated through
        // a lazily-allocated SubtreeChain<T>: the first ctx.subtask call in a
        // body allocates the chain (rooted at the caller's subtree slot in
        // its parent_view); each subsequent call reserves another slot in the
        // chunked chain. Whoever drains chain.pending to 0 walks the chain
        // in order, folds, and writes the result into the caller's subtree
        // slot. This lifts the previous fixed cap on subtask calls per body —
        // additional chunks are allocated on demand via global_malloc.
        template<typename NewTaskType>
        __device__ void det_view_setup_for_subtask(NewTaskType* new_task, uint64_t spawn_count) {
            if constexpr (!std::is_void_v<FlowTaskType>) {
                using TP_local = typename FlowTaskType::task_path_type;
                using injected_chain_local = typename std::remove_reference_t<TP_local>::injected_chain_type;
                using full_chain_local = typename ConvertTupleToHolderChain<injected_chain_local>::type;
                constexpr size_t det_idx_local =
                    FindDeterministicReduceIndex<full_chain_local, 0, full_chain_local::num_holders>::value;
                constexpr bool has_det_local = det_idx_local < full_chain_local::num_holders;

                if constexpr (has_det_local) {
                    using det_holder_local = typename full_chain_local::template holder_at<det_idx_local>;
                    using det_reducer_local = std::decay_t<decltype(det_holder_local::lambda)>;
                    using det_value_local = typename det_reducer_local::value_type;

                    auto* parent_view = static_cast<DetView<det_value_local>*>(current_task->det_view_array);
                    andes_assert(parent_view != nullptr,
                                 "ctx.subtask: parent task has no det_view_array — recurse body running outside a deterministic_reduce flow?\n");

                    // Caller's body slot in parent_view; subtree slot is at body_slot + 1.
                    uint64_t body_slot = current_task->det_view_slot_idx + my_tid * SLOTS_PER_CHILD;
                    uint64_t subtree_slot = body_slot + 1u;

                    // Allocate the chain on the first call inside this body.
                    auto* chain = static_cast<SubtreeChain<det_value_local>*>(det_subtask_chain);
                    if (chain == nullptr) {
                        void* cmem = andes::global_malloc(sizeof(SubtreeChain<det_value_local>));
                        andes_assert(cmem != nullptr,
                                     "ctx.subtask: failed to allocate SubtreeChain\n");
                        chain = static_cast<SubtreeChain<det_value_local>*>(cmem);
                        chain->parent_view      = parent_view;
                        chain->subtree_slot_idx = subtree_slot;
                        chain->count            = 0u;
                        // Start at 1 — the body's DETERMINISTIC_REDUCE op
                        // will release this token after writing the body
                        // slot. Each ctx.subtask call below atomicAdds 1.
                        chain->pending          = 1u;
                        chain->head             = nullptr;
                        chain->tail             = nullptr;
                        chain->identity         = det_reducer_local::default_value();
                        det_subtask_chain = static_cast<void*>(chain);
                    }

                    // Reserve a chain slot for this call's sub-DetView fold.
                    det_value_local* slot_ptr = subtree_chain_reserve_slot<det_value_local>(chain);
                    andes_assert(slot_ptr != nullptr,
                                 "ctx.subtask: failed to allocate SubtreeChunk\n");

                    // Outstanding contributions += 1 (this sub-DetView's fold
                    // is now owed). Decremented when the fold lands.
                    atomicAdd(&chain->pending, 1u);

                    auto* sub_view = DetView<det_value_local>::allocate(
                        spawn_count,
                        /*parent=*/nullptr,            // cascade is into the chain, not a DetView
                        /*parent_slot=*/slot_ptr,
                        /*parent_pending=*/&chain->pending,
                        chain->identity,
                        /*parent_chain=*/chain);
                    andes_assert(sub_view != nullptr,
                                 "ctx.subtask: failed to allocate sub-DetView (M=", spawn_count, ")\n");

                    new_task->det_view_array    = static_cast<void*>(sub_view);
                    new_task->det_view_slot_idx = 0;
                    new_task->det_subtask_count = 0;
                    new_task->det_subtask_chain = nullptr;

                    det_subtask_count = static_cast<uint32_t>(chain->count);
                    __threadfence();
                }
            }
        }

        // deterministic_aggregate analog of det_view_setup_for_subtask.
        // The chain stored on ctx (det_subtask_chain) is shared with the
        // det_reduce path — at most one of det_reduce / det_aggregate
        // appears in a flow (enforced by the FOR_EACH static_assert), so
        // only one of these setup paths fires per ctx.subtask call.
        template<typename NewTaskType>
        __device__ void det_aggregate_view_setup_for_subtask(NewTaskType* new_task, uint64_t spawn_count) {
            if constexpr (!std::is_void_v<FlowTaskType>) {
                using TP_local = typename FlowTaskType::task_path_type;
                using injected_chain_local = typename std::remove_reference_t<TP_local>::injected_chain_type;
                using full_chain_local = typename ConvertTupleToHolderChain<injected_chain_local>::type;
                constexpr size_t det_agg_idx_local =
                    FindDeterministicAggregateIndex<full_chain_local, 0, full_chain_local::num_holders>::value;
                constexpr bool has_det_agg_local = det_agg_idx_local < full_chain_local::num_holders;

                if constexpr (has_det_agg_local) {
                    // Recover the lambda return type → element type. Stride-2
                    // sub-views always use LeafContrib<E> as their slot type
                    // (matches the parent's slot type by construction — only
                    // recurse-bearing chains spawn here, and AggregateNeeds-
                    // SubtreeSlots forces LeafContrib<E> for those).
                    //
                    // det_agg_idx_local is the index in the INJECTED chain
                    // (full_chain_local). The matching type-pairs and holder
                    // lookups must use that same chain — using the un-injected
                    // flow_chain_type silently misaligns indices when metadata
                    // holders are inserted before the det_aggregate (which is
                    // the common case once BUILD_METADATA is in the segment).
                    using IAT_local = typename FlowTaskType::initial_args_tuple;
                    using injected_type_pairs_local =
                        typename DetermineOriginalArguments<full_chain_local, DummyContext, 0, IAT_local>::type;
                    using det_agg_input_args_local =
                        typename GetInputTypesAt<injected_type_pairs_local, det_agg_idx_local>::type;
                    using det_agg_holder_local =
                        typename full_chain_local::template holder_at<det_agg_idx_local>;
                    using det_agg_lambda_return_local =
                        typename ApplyArgsToHolderWithContext<det_agg_holder_local, DummyContext, det_agg_input_args_local>::type;
                    using E_local = typename det_agg_element_of<det_agg_lambda_return_local>::type;
                    using SlotT_local = LeafContrib<E_local>;

                    // Phase 3 (stride-2) cascade now uses AggNode + AggChain
                    // (see agg_phase3.cuh). The parent task carries an
                    // AggNode* via det_aggregate_view; this ctx.subtask call
                    // appends a slot to the body's AggChain and allocates a
                    // sub-AggNode whose cascade lands in that chain slot.
                    using ParentNodeT = AggNode<E_local>;
                    using ChainT      = AggChain<E_local>;
                    using SlotT       = AggSlot<E_local>;

                    auto* parent_node = static_cast<ParentNodeT*>(
                        current_task->det_aggregate_view);
                    andes_assert(parent_node != nullptr,
                                 "ctx.subtask: parent task has no AggNode — recurse body running outside a deterministic_aggregate flow?\n");

                    const uint64_t body_slot = current_task->det_view_slot_idx + my_tid * SLOTS_PER_CHILD;
                    const uint32_t subtree_slot_idx = static_cast<uint32_t>(body_slot + 1u);

                    // Lazy chain allocation on first ctx.subtask in this body.
                    auto* chain = static_cast<ChainT*>(det_subtask_chain);
                    if (chain == nullptr) {
                        void* cmem = andes::global_malloc(sizeof(ChainT));
                        andes_assert(cmem != nullptr,
                                     "ctx.subtask: AggChain alloc failed\n");
                        chain = static_cast<ChainT*>(cmem);
                        chain->parent_node     = parent_node;
                        chain->parent_slot_idx = subtree_slot_idx;
                        chain->count           = 0u;
                        chain->pending         = 1u;  // body release token
                        chain->_pad            = 0u;
                        chain->total_elements  = 0;
                        chain->head            = nullptr;
                        chain->tail            = nullptr;
                        det_subtask_chain = static_cast<void*>(chain);
                    }

                    SlotT* slot_ptr = agg_chain_reserve_slot<E_local>(chain);
                    andes_assert(slot_ptr != nullptr,
                                 "ctx.subtask: AggChunk reserve_slot failed\n");

                    // Sub-view cascade owes one decrement on chain.pending
                    // when it lands its tagged-CHILD slot.
                    atomicAdd(&chain->pending, 1u);

                    // Allocate sub-AggNode for the spawned subtask. Stride-2.
                    // Inherits op context from the parent.
                    const uint32_t sub_fanout = static_cast<uint32_t>(spawn_count) * 2u;
                    auto* sub_node = agg_node_alloc<E_local>(
                        parent_node->op,
                        /*parent=*/nullptr,        // cascade goes through chain
                        /*parent_slot=*/slot_ptr,
                        /*parent_pending=*/&chain->pending,
                        /*parent_chain=*/chain,
                        /*fanout=*/sub_fanout,
                        /*depth=*/parent_node->depth + 1u);
                    andes_assert(sub_node != nullptr,
                                 "ctx.subtask: AggNode alloc failed (M=", spawn_count, ")\n");
                    agg_node_register<E_local>(parent_node->op, sub_node);

                    new_task->det_aggregate_view = static_cast<void*>(sub_node);
                    new_task->det_view_array    = nullptr;
                    new_task->det_view_slot_idx = 0;
                    new_task->det_subtask_count = 0;
                    new_task->det_subtask_chain = nullptr;

                    det_subtask_count = static_cast<uint32_t>(chain->count);
                    __threadfence();
                }
            }
        }

    public:

        // Rule 3 — first-class saturation signal for the no-reduce case. A
        // recurse->reduce flow coarsens automatically (the fold in ctx.subtask),
        // but a recurse WITHOUT a reducer (nothing to fold into, e.g. karatsuba)
        // can read this to trigger ITS OWN serial base case once the GPU is
        // saturated — the same runtime-knee signal, exposed to user code. True
        // when .saturate() auto-knee has latched, or a manual .saturate<W>()'s
        // frontier is reached. NOTE: coarsening only pays off for SPAWN-bound
        // recursions; a compute-bound leaf (karatsuba's O(n^1.58)) gains little.
        __device__ bool saturated() const {
            return (recurse_saturate == 0xFFFFFFFFu) ? auto_saturated
                 : (recurse_saturate != 0)           ? (recurse_frontier >= recurse_saturate)
                 :                                      false;
        }

        // Close fold: a folded node `r` was not killed, so it arrives at the
        // close. The first such arrival of this task submits the close task for
        // it, exactly as that node's own RecurseTask would have (RecurseTask::
        // run); later ones are dropped (CLOSE keeps only one arrival's args).
        template<typename R>
        __device__ void fold_close_arrive(const R& r) {
            if constexpr (!std::is_void_v<FlowTaskType> && !std::is_same_v<ExecutorType, void>) {
                if (_fold_arrived) return;
                _fold_arrived = true;
                constexpr size_t continuation = FlowTaskType::task_index + 1;
                using TPc = std::remove_reference_t<typename FlowTaskType::task_path_type>;
                using IAT = typename FlowTaskType::initial_args_tuple;
                if constexpr (continuation < TPc::task_count) {
                    auto result_pack = make_arg_pack(r);
                    auto* next = current_task->task_path_ptr->template createNextTask<continuation, IAT>(
                        result_pack,
                        current_task->reducer_ptr,
                        current_task->future_ptr,
                        current_task->carry_ptr,
                        current_task->parent_reducer_ptr,
                        false);
                    if (next != nullptr) executor->submit(next, round);
                }
            }
        }

        // Cooperative yield inside a .recurse() functor: end this task now and
        // continue it later as a subtask `func(state...)` (a new task in a later
        // round), so long-running recursive work runs in slices and other tasks
        // and flows get the GPU in between. The resumed task carries this task's
        // contribution, so this one is killed. When a stop is pending nothing is
        // re-enqueued. Returns true if rescheduled. (With .saturate() coarsening
        // active, the subtask may run inline like any ctx.subtask.)
        template<typename F, typename... SubArgs>
        __device__ bool yield(F func, SubArgs... state) {
            this->filter_passed = false;
            if (stop_requested()) {
                if (block_id == 0) stop_detail::note_skipped(task_path->stop_, 1ull);
                return false;
            }
            subtask_impl</*AllowFold=*/false>(func, state...);   // never inline: give the thread up
            return true;
        }

        // Spawn a recursive subtask with a lambda and args. Once the flow's stop
        // scope is stopped, subtask() spawns (and folds) nothing.
        template<typename F, typename... SubArgs>
        __device__ void subtask(F func, SubArgs... sub_args) {
            subtask_impl</*AllowFold=*/true>(func, sub_args...);
        }

        // The subtask acts as the same chain position and enqueues the next group on completion
        template<bool AllowFold, typename F, typename... SubArgs>
        __device__ void subtask_impl(F func, SubArgs... sub_args) {
            if constexpr (!std::is_void_v<FlowTaskType> && !std::is_same_v<ExecutorType, void>) {
                andes_assert(in_recurse, "ctx.subtask() can only be called inside a .recurse() functor\n");
                if (stop_detail::is_stopped(task_path->stop_)) {   // stopped flow: spawn nothing
                    if (block_id == 0) stop_detail::note_skipped(task_path->stop_, 1ull);
                    return;
                }

                // Automatic Lever B fold: if this is a recurse->reduce flow and
                // the live recurse frontier already saturates the GPU, run this
                // child's subtree inline (single-thread, single-unit child ==
                // current size) and fold via the reducer instead of spawning —
                // more tasks past saturation only add overhead. No user serial
                // case. Gated at compile time by _RRI::has_reduce (compiled out
                // for non-recurse->reduce flows) and at runtime by
                // recurse_saturate!=0 (a flow without .saturate<W>() never folds
                // — byte-identical path).
                // A coroutine (a state derived from andes::coro_state) never folds: its
                // suspensions, forks and join frames re-enqueue it as real tasks,
                // and inline nesting of those frames would overflow the device stack.
                if constexpr (AllowFold && _RRI::has_reduce && block_size == 1 &&
                              !(std::is_base_of_v<andes::coro_state, std::decay_t<SubArgs>> || ...)) {
                    // recurse_saturate: 0xFFFFFFFF = .saturate() auto (fold on the
                    // executor's runtime knee latch); 0 = off (no coarsening);
                    // else = manual .saturate<W>() (fold at a fixed frontier width).
                    bool _fold = (recurse_saturate == 0xFFFFFFFFu) ? auto_saturated
                               : (recurse_saturate != 0)           ? (recurse_frontier >= recurse_saturate)
                               :                                      false;
                    // With a heartbeat or a depth cap (ANDES_FOLD_MAX_DEPTH) the fold
                    // carries this context, to spawn past the cap / after a split.
#if ANDES_RECURSE_HEARTBEAT_NS > 0 || ANDES_FOLD_MAX_DEPTH > 0
                    if (_fold && !heartbeat_split()) {
                        _fold_acc = andes::fold_combine<typename _RRI::R, typename _RRI::E>(
                            _fold_acc,
                            andes::serial_eval_promoting<typename _RRI::E, typename _RRI::R>(this, 0u, func, sub_args...));
                        _did_fold = true;
                        return;
                    }
#else
                    if (_fold) {
                        _fold_acc = andes::fold_combine<typename _RRI::R, typename _RRI::E>(
                            _fold_acc,
                            andes::serial_eval<typename _RRI::E, typename _RRI::R>(func, sub_args...));
                        _did_fold = true;
                        return;
                    }
#endif
                }
                // Close fold (recurse -> close, no reducer): same saturation
                // trigger, but the child's subtree is walked inline with an
                // explicit stack and only its close arrival is kept (see
                // SerialCloseCtx). Never for coroutines or monadic results.
                if constexpr (AllowFold && _close_fold && block_size == 1 &&
                              !(std::is_base_of_v<andes::coro_state, std::decay_t<SubArgs>> || ...)) {
                    using _SC = andes::SerialCloseCtx<TaskPathContext, F, SubArgs...>;
                    using _RT = decltype(std::declval<const typename _SC::Pack&>().apply_with_context(
                        std::declval<F>(), std::declval<_SC&>()));
                    if constexpr (!andes::close_fold_result_monadic<_RT>()) {
                        bool _fold = (recurse_saturate == 0xFFFFFFFFu) ? auto_saturated
                                   : (recurse_saturate != 0)           ? (recurse_frontier >= recurse_saturate)
                                   :                                      false;
                        if (_fold && !heartbeat_split()) {
                            _SC sctx(this);
                            sctx.run(typename _SC::Item(func, typename _SC::Pack(sub_args...)));
                            return;
                        }
                    }
                }
                constexpr size_t continuation = FlowTaskType::task_index + 1;
                using TP = typename FlowTaskType::task_path_type;
                using IAT = typename FlowTaskType::initial_args_tuple;

                auto arg_pack = make_arg_pack(sub_args...);
                using TaskType = RecurseTask<TP, continuation, IAT, ExecutorType, 1, block_size, F, SubArgs...>;

                void* mem = global_malloc_fused(sizeof(TaskType));  // bulk recurse task: device-first, host-overflow (no device atomics on it)
                andes_assert(mem != nullptr, "Failed to allocate RecurseTask\n");

                auto* new_task = new (mem) TaskType(
                    current_task->task_path_ptr, executor, func, arg_pack, DIMS<1>(1));
                new_task->reducer_ptr = current_task->reducer_ptr;
                new_task->parent_reducer_ptr = current_task->reducer_ptr;
                new_task->future_ptr = current_task->future_ptr;
                new_task->carry_ptr = current_task->carry_ptr;
                new_task->saturate = recurse_saturate;   // Lever B: propagate saturation width to child

                det_view_setup_for_subtask(new_task, /*spawn_count=*/1u);
                det_aggregate_view_setup_for_subtask(new_task, /*spawn_count=*/1u);

                __threadfence();
                executor->submit(new_task, round);
            }
        }

        template<uint32_t M, typename F, typename... SubArgs>
        __device__ void subtask(DIMS<M> sub_dims, F func, SubArgs... sub_args) {
            if constexpr (!std::is_void_v<FlowTaskType> && !std::is_same_v<ExecutorType, void>) {
                andes_assert(in_recurse, "ctx.subtask() can only be called inside a .recurse() functor\n");
                if (stop_detail::is_stopped(task_path->stop_)) {   // stopped flow: spawn nothing
                    if (block_id == 0) stop_detail::note_skipped(task_path->stop_, 1ull);
                    return;
                }

                constexpr size_t continuation = FlowTaskType::task_index + 1;
                using TP = typename FlowTaskType::task_path_type;
                using IAT = typename FlowTaskType::initial_args_tuple;

                auto arg_pack = make_arg_pack(sub_args...);
                using TaskType = RecurseTask<TP, continuation, IAT, ExecutorType, M, block_size, F, SubArgs...>;

                void* mem = global_malloc_fused(sizeof(TaskType));  // bulk recurse task: device-first, host-overflow (no device atomics on it)
                andes_assert(mem != nullptr, "Failed to allocate RecurseTask\n");

                auto* new_task = new (mem) TaskType(
                    current_task->task_path_ptr, executor, func, arg_pack, sub_dims);
                new_task->reducer_ptr = current_task->reducer_ptr;
                new_task->parent_reducer_ptr = current_task->reducer_ptr;
                new_task->future_ptr = current_task->future_ptr;
                new_task->carry_ptr = current_task->carry_ptr;
                new_task->saturate = recurse_saturate;   // Lever B: propagate saturation width to child

                det_view_setup_for_subtask(new_task, /*spawn_count=*/sub_dims.get_size());
                det_aggregate_view_setup_for_subtask(new_task, /*spawn_count=*/sub_dims.get_size());

                __threadfence();
                executor->submit(new_task, round);
            }
        }

        // Helper methods for for_each
        __host__ __device__ auto get_coords() const {
            if constexpr (std::is_void_v<FlowTaskType>) {
                // Type deduction placeholder - return DIMS<1> (DIMS<0> not allowed in device code)
                return DIMS<1>{0};
            } else {
                return current_task->dims.get_dims_from_tid(my_tid);
            }
        }

        __host__ __device__ auto get_max_coords() const {
            if constexpr (std::is_void_v<FlowTaskType>) {
                // Type deduction placeholder
                return DIMS<1>{0};
            } else {
                return current_task->dims;
            }
        }
        
        __device__ uint64_t get_task_id() const {
            return my_tid;
        }
        
        __device__ uint32_t get_block_rank() const {
            return block_id;
        }

        // Get block team - threads within the same block_size group
        __device__ auto get_block_team() const {
            if constexpr (std::is_void_v<FlowTaskType>) {
                return cooperative_groups::this_thread();
            } else {
                return cooperative_groups::tiled_partition<block_size>(cooperative_groups::this_thread_block());
            }
        }

        // Sub-block tile of N threads partitioned off this task's block team.
        // Users who want cooperative tiles within a block call this with the
        // tile width they need; N must be a power-of-2 divisor of block_size.
        // Call `.thread_rank()` on the returned tile to get the rank-within-tile.
        template<uint32_t N>
        __device__ auto get_tile_team() const {
            static_assert(N > 0 && (N & (N - 1)) == 0,
                "\n\n"
                "================================================================================\n"
                "ERROR: get_tile_team<N>() requires N to be a power of 2.\n"
                "--------------------------------------------------------------------------------\n"
                "CUDA cooperative_groups::tiled_partition<N> only accepts powers of two:\n"
                "  1, 2, 4, 8, 16, 32.\n"
                "Also: N must be a divisor of the active block_size set via .block<N>().\n"
                "================================================================================\n");
            if constexpr (std::is_void_v<FlowTaskType>) {
                return cooperative_groups::this_thread();
            } else {
                return cooperative_groups::tiled_partition<N>(get_block_team());
            }
        }

        // Lightweight N-wide (N<=32) sub-warp team (see andes::LightTileTeam and
        // LightCtx::get_light_tile_team) — native __syncwarp/__shfl_*_sync, no cg tile.
        // Mirrored here so a functor using it compiles under both the heavy
        // FlowTask::run (TaskPathContext) path and the typed-kernel (LightCtx) path.
        template<uint32_t N>
        __device__ LightTileTeam<N> get_light_tile_team() const {
            static_assert(N <= 32, "get_light_tile_team<N>(): N must be <= 32 (sub-warp width).");
            return LightTileTeam<N>{};
        }

        // Opt-in lightweight whole-block team (see andes::LightBlockTeam and
        // LightCtx::get_full_block_team). sync()/shfl()/thread_rank() lower to
        // __syncthreads() + threadIdx rather than the cooperative_groups tile
        // path, which for BS>32 is materially faster on sync/atomic-heavy
        // block<BS> kernels. Spans the whole block, so ExpectBS must equal the
        // group's block_size (compile error otherwise). Mirrored here so a
        // functor using it compiles under both the heavy FlowTask::run
        // (TaskPathContext) path and the typed-kernel (LightCtx) path.
        template<uint32_t ExpectBS>
        __device__ auto get_full_block_team() const {
            if constexpr (std::is_void_v<FlowTaskType>) {
                return cooperative_groups::this_thread();
            } else {
                static_assert(ExpectBS == block_size,
                    "get_full_block_team<N>(): N must equal the flow's active "
                    "block_size (the .block<N>() applied to this op). This team "
                    "syncs the whole CUDA block via __syncthreads(), so its width "
                    "is fixed to the group's true block_size.");
                return LightBlockTeam<block_size>{};
            }
        }

        template <typename T>
        __device__ LocalVector<T> * get_shared_vector(uint32_t default_capacity){

            auto block_team = get_block_team();

            // The LocalVector header lives in shared memory. Broadcast its
            // allocator OFFSET (not the pointer) and re-derive the pointer from
            // shared_base() on every thread: a pointer value sent through
            // shfl() loses nvcc's shared provenance, turning every header
            // access/atomic into a generic LD/ST/ATOM (same fix as
            // smem_allocator::allocate(n, team)).
            uint32_t off = 0u;

            //first thread in the block
            if (block_id == 0){

                void* mem = shared_allocator.allocate(sizeof(LocalVector<T>));
                // Pre-allocate the backing buffer at the requested capacity.
                // Previously the constructor argument was dropped (vector got
                // capacity=0), forcing grow() to fire on the first push_back.
                // Honouring the hint removes that branch from the hot path
                // and gives gallatin a uniform size up front.
                new(mem) LocalVector<T>(default_capacity);
                off = static_cast<uint32_t>(static_cast<uint8_t*>(mem) - shared_allocator.shared_base());

            }

            off = block_team.shfl(off, 0);

            return reinterpret_cast<LocalVector<T>*>(shared_allocator.shared_base() + off);

        }
        
        template<typename T>
        __device__ T* get_backing_array(size_t index) const {
            // TODO: backing arrays need a different solution without metadata
            // For now, return nullptr
            return nullptr;
        }
    };
    
    template<typename FlowTaskType>
    __device__ auto make_context(FlowTaskType* task, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) {
        // Use the tid passed from executor (already gated and calculated correctly)
        // Fields (after the leading data): filter_passed=true, was_skipped=false, is_first=false
        auto ctx = TaskPathContext<FlowTaskType>{this, allocator, executor_ptr, round, task, tid, block_id, true, false, false};
        ctx.is_first = task->is_first && (ctx.get_task_id() == 0) && (block_id == 0);
        // Carry the task-level det_subtask_count into ctx so the per-tid path
        // in DETERMINISTIC_REDUCE op sees it. RecurseTask propagates the count
        // on the continuation task; without this copy, the continuation's
        // freshly-made ctx would always show 0 and the op would
        // over-decrement, finalizing the view before the subtasks land.
        ctx.det_subtask_count = task->det_subtask_count;
        ctx.det_subtask_chain = task->det_subtask_chain;
        return ctx;
    }

    // Recurse-flavored context. Identical layout to TaskPathContext
    // (no new data members) — only difference is that RecurseContext
    // exposes `subtask(...)` methods that spawn RecurseTask children.
    //
    // The dispatcher (task.cuh's RECURSE branch + recurse_task.cuh's
    // RecurseTask::run) wraps a plain TaskPathContext into a
    // RecurseContext exactly before invoking a user `.recurse()`
    // functor; everywhere else operators see the bare TaskPathContext.
    // That gives a COMPILE-TIME error on `ctx.subtask(...)` calls from
    // any non-recurse operator (the method literally doesn't exist on
    // TaskPathContext).
    template<typename FlowTaskType, typename Self = void>
    struct RecurseContext : TaskPathContext<FlowTaskType>, recurse_self_slot<Self> {
        using base = TaskPathContext<FlowTaskType>;
        using base::base;

        __device__ RecurseContext(const base& b, const Self* self) : base(b) {
            this->in_recurse = true;
            this->coro_self_ = self;
        }

        // Coroutine hooks (utils/coro.cuh): re-enqueue the running functor with
        // new state as a real subtask (coroutines never fold); yield_self is
        // ctx.yield(self, state...).
        template<typename... A, typename S = Self, std::enable_if_t<!std::is_void_v<S>, int> = 0>
        __device__ void respawn(A... a) { this->template subtask_impl</*AllowFold=*/false>(*this->coro_self_, a...); }
        template<typename... A, typename S = Self, std::enable_if_t<!std::is_void_v<S>, int> = 0>
        __device__ bool yield_self(A... a) { return this->yield(*this->coro_self_, a...); }

        // Slice-copy from a base TaskPathContext. Used by the framework
        // to lift a regular ctx into a recurse-flavoured one for the
        // duration of a recurse functor invocation. We flip in_recurse=true
        // so the base class's subtask() (which carries the
        // hyperreducer/det_aggregate setup helpers) doesn't trip its
        // andes_assert(in_recurse) guard.
        __device__ explicit RecurseContext(const base& b) : base(b) { this->in_recurse = true; }

        // No override of subtask() — we deliberately inherit
        // TaskPathContext::subtask(...) and subtask(DIMS<M>, ...) so the
        // det_view_setup_for_subtask / det_aggregate_view_setup_for_subtask
        // helpers run for recurse-with-deterministic_reduce and
        // recurse-with-deterministic_aggregate chains. The type-level
        // discrimination "subtask only legal inside recurse" is still
        // provided by the runtime in_recurse check (set to true here, set
        // to false on bare TaskPathContext).
    };

    // Build a RecurseContext directly (used by RecurseTask::run, which
    // doesn't first build a TaskPathContext).
    template<typename FlowTaskType>
    __device__ auto make_recurse_context(FlowTaskType* task, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) {
        auto base = make_context(task, allocator, round, tid, block_id);
        return RecurseContext<FlowTaskType>{base};
    }
    template<typename FlowTaskType, typename Self>
    __device__ auto make_recurse_context(FlowTaskType* task, const Self* self, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) {
        auto base = make_context(task, allocator, round, tid, block_id);
        return RecurseContext<FlowTaskType, Self>{base, self};
    }

private:
    // Step 4: Type-level transformation for subflow holders
    template<typename Holder>
    struct TransformHolderType {
        using type = Holder;  // Default: no change
    };
    
    template<typename SubFlowType>
    struct TransformHolderType<subflow_holder<SubFlowType>> {
        using SubFlowExecutor = typename SubFlowType::executor_type;
        using SubFlowTaskPath = TaskPath<SubFlowType, SubFlowExecutor>;
        using type = subflow_holder_with_taskpath<SubFlowTaskPath>;
    };
    
    // Transform CudaTuple of holders
    template<typename HolderTuple>
    struct TransformHolderTuple;
    
    template<typename... Holders>
    struct TransformHolderTuple<CudaTuple<Holders...>> {
        using type = CudaTuple<typename TransformHolderType<Holders>::type...>;
    };
    
    // Step 4: Transform subflow holders to contain TaskPath pointers
    template<typename InjectedTuple>
    __host__ static auto transform_subflow_holders(InjectedTuple injected) {
        constexpr size_t tuple_size = InjectedTuple::size();
        return transform_subflow_holders_impl(injected, std::make_index_sequence<tuple_size>{});
    }
    
    template<typename InjectedTuple, size_t... Is>
    __host__ static auto transform_subflow_holders_impl(InjectedTuple injected, std::index_sequence<Is...>) {
        return CudaTuple{transform_holder<Is>(injected)...};
    }
    
    template<size_t I, typename InjectedTuple>
    __host__ static auto transform_holder(InjectedTuple& injected) {
        auto& holder = injected.template get<I>();
        
        // Check if this is a subflow_holder (not already transformed)
        if constexpr (holder.operation == operator_type::SUBFLOW) {
            // Check if holder has 'subflow' member (original) or 'device_taskpath' (already transformed)
            if constexpr (requires { holder.subflow; }) {
                // Original subflow_holder - transform it
                auto finalized = holder.subflow.finalize_with_result();
                auto* taskpath_ptr = finalized.device_taskpath();   // built once by finalize_with_result()
                using TaskPathType = std::remove_pointer_t<decltype(taskpath_ptr)>;
                return subflow_holder_with_taskpath<TaskPathType>{taskpath_ptr};
            } else {
                // Already transformed - keep as is
                return holder;
            }
        } else {
            // Keep other holders unchanged
            return holder;
        }
    }
    
public:
    
    // Static method to construct TaskPath on device with proper vtable
    // Returns TaskPath with transformed holder types (subflows become TaskPath pointers)
    __host__ static auto copy_to_device(FlowType flow_obj) {
        // Drain any framework allocations from prior flows BEFORE we add new
        // ones. This is the natural cleanup boundary — the user has just
        // finished a previous flow's launch_tasks() (which is the timed
        // region) and is now host-side building the next flow. The drain
        // therefore lives between timed regions, never inside one.
        andes::drain_framework_registry();

        // Construct injected tuple on host (now includes transformed subflow holders)
        auto injected = ConstructInjectedTuple<flow_chain_type, injected_chain_type>::construct(flow_obj.to_chain());

        // Allocate device memory for the output pointer
        TaskPath** d_out_ptr;
        cudaMalloc(&d_out_ptr, sizeof(TaskPath*));

        assert(d_out_ptr != nullptr);

        // Allocate and construct in a single kernel using global allocator.
        // We deliberately surface both kinds of failure as exceptions instead
        // of returning nullptr: any later kernel launch (submit_with_future_kernel,
        // …) takes `this` by pointer and dereferences it unconditionally, so a
        // silent null here gets masked downstream by a cudaErrorIllegalAddress
        // on `task_path->set_executor(...)` — hiding the real cause.
        //   1. Kernel launch / sync error: e.g. cudaErrorSymbolNotFound when
        //      the global allocator's boot kernel symbol can't be resolved
        //      (broken Gallatin patch, anon-namespace TU mismatch under
        //      -rdc=true + -O>0). Anything that makes the synchronize return
        //      non-success.
        //   2. global_malloc returning null inside the kernel: the allocator
        //      either ran out of headroom or wasn't initialised. The kernel
        //      writes nullptr to out_ptr in that case.
        allocate_and_construct_taskpath_kernel<TaskPath, injected_chain_type><<<1, 1>>>(d_out_ptr, injected);
        cudaError_t setup_err = cudaDeviceSynchronize();

        TaskPath* d_task_path = nullptr;
        cudaMemcpy(&d_task_path, d_out_ptr, sizeof(TaskPath*), cudaMemcpyDeviceToHost);
        cudaFree(d_out_ptr);

        if (setup_err != cudaSuccess) {
            throw std::runtime_error(
                std::string("TaskPath setup kernel failed: ") +
                cudaGetErrorString(setup_err) +
                ". Check that init_global_allocator() succeeded — if its boot "
                "kernel returned cudaErrorSymbolNotFound, the allocator was "
                "not fully initialised (a common cause is an anonymous-"
                "namespace mismatch in the allocator header under -rdc=true "
                "+ -O>0).");
        }
        if (d_task_path == nullptr) {
            throw std::runtime_error(
                "TaskPath allocation returned nullptr from "
                "allocate_and_construct_taskpath_kernel: global_malloc() "
                "failed on device. Ensure init_global_allocator() ran "
                "before submitting a flow, and that the allocator has "
                "enough headroom for the TaskPath instance.");
        }

        return d_task_path;
    }
    
    // Helper to convert transformed tuple to flow type with ExecutorType
    template<typename TransformedTuple>
    struct ConvertTransformedTupleToFlow;
    
    template<typename... TransformedHolders>
    struct ConvertTransformedTupleToFlow<CudaTuple<TransformedHolders...>> {
        using type = flow<ExecutorType, TransformedHolders...>;
    };
    
    // Implement virtual methods from TaskPathBase
    __device__ bool isFinished() const override {
        return current_group >= fused_groups.size();
    }
    
    // Type-safe sequential task creation
    // Uses compile-time computed N_DIMS based on previous segment
    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs>
    __device__ GpuTaskBase* createNextTask(ArgPack<OutputArgs...> output_args, bool is_first) {
        constexpr uint32_t N_DIMS = ComputeTaskNDims<fused_groups_type, Index>::value;
        auto dims = make_default_dims<N_DIMS>();
        return createNextTask<Index, InitialArgsTuple>(output_args, dims, nullptr, nullptr, nullptr, nullptr, is_first);
    }
    
    // Overload with reducer parameter
    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs>
    __device__ GpuTaskBase* createNextTask(ArgPack<OutputArgs...> output_args, ReducerMetadataBase* reducer, bool is_first) {
        constexpr uint32_t N_DIMS = ComputeTaskNDims<fused_groups_type, Index>::value;
        auto dims = make_default_dims<N_DIMS>();
        return createNextTask<Index, InitialArgsTuple>(output_args, dims, reducer, nullptr, nullptr, nullptr, is_first);
    }
    
    // Overload with reducer, future, carry, and parent_reducer parameters
    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs>
    __device__ GpuTaskBase* createNextTask(ArgPack<OutputArgs...> output_args, ReducerMetadataBase* reducer, void* future, void* carry, ReducerMetadataBase* parent_reducer, bool is_first, void** args_out = nullptr, void* mem = nullptr) {
        constexpr uint32_t N_DIMS = ComputeTaskNDims<fused_groups_type, Index>::value;
        auto dims = make_default_dims<N_DIMS>();
        return createNextTask<Index, InitialArgsTuple>(output_args, dims, reducer, future, carry, parent_reducer, is_first, args_out, mem);
    }

    // ANDES_STAGE_CHAIN: two continuation-task slots per TaskPath (ping-pong: a
    // chain's stage k+2 task is still running when it creates stage k+4's).
    alignas(16) unsigned char chain_slot[2][ANDES_CHAIN_SLOT_BYTES > 0 ? ANDES_CHAIN_SLOT_BYTES : 1];
    unsigned int chain_slot_busy[2] = {0u, 0u};
    /// Claim a free chain slot (nullptr if both are in flight); release with *busy = 0.
    __device__ void* claim_chain_slot(unsigned int** busy) {
        for (int i = 0; i < 2; ++i)
            if (atomicCAS(&chain_slot_busy[i], 0u, 1u) == 0u) { *busy = &chain_slot_busy[i]; return chain_slot[i]; }
        *busy = nullptr;
        return nullptr;
    }
    
private:
    // Helper to create DIMS with all dimensions = 1
    template<uint32_t N_DIMS>
    __device__ static DIMS<N_DIMS> make_default_dims() {
        return make_default_dims_impl<N_DIMS>(std::make_index_sequence<N_DIMS>{});
    }

    template<uint32_t N_DIMS, size_t... Is>
    __device__ static DIMS<N_DIMS> make_default_dims_impl(std::index_sequence<Is...>) {
        return DIMS<N_DIMS>(((void)Is, 1)...);  // Each dimension = 1, (void)Is suppresses warning
    }

public:
    // Map fused group index to starting holder index in injected chain.
    // Public so handlers in task.cuh (e.g. FILTER cleanup) can locate the
    // current holder's position in the full injected chain.
    // Prefix sums of the fused group sizes: group G starts at holder
    // group_start[G] of the injected chain (group_start[num_groups] = total).
    // A constexpr loop, so O(1) instantiation depth in the number of groups
    // (the previous Impl<Idx + 1, ...> walk recursed once per group).
    template<typename T> struct FusedGroupStarts;
    template<typename... Gs> struct FusedGroupStarts<CudaTuple<Gs...>> {
        static constexpr size_t n = sizeof...(Gs);
        static constexpr std::array<size_t, n + 1> start = [] {
            std::array<size_t, n + 1> a{};
            constexpr size_t sz[] = {std::decay_t<Gs>::size()..., 0};
            for (size_t k = 0; k < n; ++k) a[k + 1] = a[k] + sz[k];
            return a;
        }();
    };
    using group_starts = FusedGroupStarts<fused_groups_type>;

    template<size_t GroupIdx>
    struct GetInjectedStartIndex {
        static constexpr size_t value = group_starts::start[GroupIdx < group_starts::n ? GroupIdx : group_starts::n];
    };

    // Inverse of GetInjectedStartIndex: the fused group whose holder range
    // [start[K], start[K+1]) contains HolderIdx, or fused_groups_type::size()
    // if none (out-of-bounds sentinel — caller should treat as "no such group").
    template<size_t HolderIdx>
    struct GetGroupContainingHolder {
        static constexpr size_t find() {
            for (size_t k = 0; k < group_starts::n; ++k)
                if (HolderIdx >= group_starts::start[k] && HolderIdx < group_starts::start[k + 1]) return k;
            return fused_groups_type::size();
        }
        static constexpr size_t value = find();
    };

public:
    // Get carried_type for a fused group from injected_type_pairs
    template<size_t GroupIdx, typename InitialArgsTuple>
    struct GetCarriedTypeForGroup {
        static constexpr size_t holder_idx = GetInjectedStartIndex<GroupIdx>::value;
        using pairs = typename WithInitialArgs<InitialArgsTuple>::injected_type_pairs;
        using type = typename GetCarriedTypeAt<pairs, holder_idx>::type;
    };
    
public:
    
    // Compile-time size of the FlowTask that createNextTask would allocate.
    // Phase 3 FOR_EACH spawn uses this to pre-reserve space in a combined
    // AggNode + FlowTask block; passing the args / dims values (rather than
    // their types) lets template-argument deduction handle OutputArgs... and
    // N_DIMS without the caller spelling them out.
    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs, uint32_t N_DIMS>
    __host__ __device__ static constexpr size_t next_task_size_for(const ArgPack<OutputArgs...>&, const DIMS<N_DIMS>&) {
        static_assert(Index < fused_groups_type::size(), "Task index out of bounds");
        using FG = std::decay_t<decltype(std::declval<fused_groups_type>().template get<Index>())>;
        using HC = decltype(HolderChain(std::declval<FG>()));
        constexpr uint32_t BlockSize = std::decay_t<decltype(std::declval<HC>().holders.template get<0>())>::block_size;
        using task_type = FlowTask<TaskPath, Index, HC, N_DIMS, BlockSize, InitialArgsTuple, OutputArgs...>;
        return sizeof(task_type);
    }

    // In-place variant: placement-new the next FlowTask into caller-provided
    // memory. Caller is responsible for reserving at least
    // `next_task_size<Index, InitialArgsTuple, OutputArgs..., N_DIMS>()`
    // bytes. The task is constructed with `is_embedded=true` so the executor's
    // per-task `global_free` path skips it.
    // Concrete FlowTask type createNextTaskInPlace<Index, InitialArgsTuple> builds
    // for these output args / dims (callers size in-place buffers with it).
    template<size_t Index, typename InitialArgsTuple, uint32_t N_DIMS, typename... OutputArgs>
    struct InPlaceTaskType {
        using FG = std::decay_t<decltype(std::declval<fused_groups_type>().template get<Index>())>;
        using HC = decltype(HolderChain(std::declval<FG>()));
        static constexpr uint32_t BlockSize = std::decay_t<decltype(std::declval<HC>().holders.template get<0>())>::block_size;
        using type = FlowTask<TaskPath, Index, HC, N_DIMS, BlockSize, InitialArgsTuple, OutputArgs...>;
    };

    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs, uint32_t N_DIMS>
    __device__ GpuTaskBase* createNextTaskInPlace(void* mem, ArgPack<OutputArgs...> output_args, DIMS<N_DIMS> dims, ReducerMetadataBase* reducer, void* future, void* carry, ReducerMetadataBase* parent_reducer, bool is_first, void** args_out = nullptr) {
        static_assert(Index < fused_groups_type::size(), "Task index out of bounds");
        // Same side effect as createNextTask_direct<0>: a seed task fills the
        // segment-boundary creator table later createNextTask calls jump through.
        if constexpr (Index == 0 && segment_count > 1)
            fill_segment_table<InitialArgsTuple>(std::make_index_sequence<segment_count>{});

        auto current_fused_group = fused_groups.template get<Index>();
        auto holder_chain = HolderChain(current_fused_group);

        using task_type = typename InPlaceTaskType<Index, InitialArgsTuple, N_DIMS, OutputArgs...>::type;
        static_assert(std::is_same_v<typename task_type::holder_chain_type_alias, decltype(holder_chain)>,
                      "InPlaceTaskType must match the chain built here");

        auto* task = new(mem) task_type(holder_chain, output_args, this, dims, dims.get_size());
        task->reducer_ptr = reducer;
        task->future_ptr = future;
        task->carry_ptr = carry;
        task->parent_reducer_ptr = parent_reducer;
        task->is_first = is_first;
        task->is_embedded = true;

        if (args_out) *args_out = &task->args;
        return task;
    }

    // Generic: create task with N_DIMS dimensions (N_DIMS deduced from dims argument)
    // ---- segment table support (see andes_flow_segment_table) ----
    static constexpr size_t flow_segment = ANDES_FLOW_SEGMENT;
    static constexpr size_t segment_count = (fused_groups_type::size() + flow_segment - 1) / flow_segment;

    // Predicted creator signature for group G: input args from the chain's
    // type pairs, dims from the previous group's FOR_EACH (if any).
    template<size_t G, typename IAT>
    struct SegmentEntry {
        using args = typename GetInputTypesAt<typename WithInitialArgs<IAT>::injected_type_pairs,
                                              GetInjectedStartIndex<G>::value>::type;
        static constexpr uint32_t ndims = ComputeTaskNDims<fused_groups_type, G>::value;
    };
    template<size_t G, typename IAT, typename... Ts>
    __device__ static GpuTaskBase* segment_creator(TaskPath* self, ArgPack<Ts...> a, DIMS<SegmentEntry<G, IAT>::ndims> d,
                                                   ReducerMetadataBase* r, void* f, void* c, ReducerMetadataBase* pr,
                                                   bool first, void** out, void* mem) {
        return self->template createNextTask_direct<G, IAT>(a, d, r, f, c, pr, first, out, mem);
    }
    template<size_t G, typename IAT, typename T> struct CreatorPtr;
    template<size_t G, typename IAT, typename... Ts>
    struct CreatorPtr<G, IAT, CudaTuple<Ts...>> {
        using fn_t = GpuTaskBase* (*)(TaskPath*, ArgPack<Ts...>, DIMS<SegmentEntry<G, IAT>::ndims>,
                                      ReducerMetadataBase*, void*, void*, ReducerMetadataBase*, bool, void**, void*);
        __device__ static void* get() { return (void*)&segment_creator<G, IAT, Ts...>; }
    };
    template<typename IAT, size_t S>
    __device__ static void fill_segment_entry() {
        if constexpr (S > 0)
            andes_flow_segment_table<TaskPath, IAT>()[S] =
                CreatorPtr<S * flow_segment, IAT, typename SegmentEntry<S * flow_segment, IAT>::args>::get();
    }
    template<typename IAT, size_t... S>
    __device__ static void fill_segment_table(std::index_sequence<S...>) {
        (fill_segment_entry<IAT, S>(), ...);   // ONE flat pack expansion over the segment starts
    }

    // Dispatcher: segment-boundary groups go through the table when the call's
    // argument/dims types match the prediction (else the direct path, as before).
    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs, uint32_t N_DIMS>
    __device__ GpuTaskBase* createNextTask(ArgPack<OutputArgs...> output_args, DIMS<N_DIMS> dims, ReducerMetadataBase* reducer, void* future, void* carry, ReducerMetadataBase* parent_reducer, bool is_first, void** args_out = nullptr, void* mem = nullptr) {
        if constexpr (Index != 0 && Index % flow_segment == 0) {
            using E = SegmentEntry<Index, InitialArgsTuple>;
            if constexpr (std::is_same_v<typename E::args, CudaTuple<OutputArgs...>> && N_DIMS == E::ndims) {
                using fn_t = typename CreatorPtr<Index, InitialArgsTuple, typename E::args>::fn_t;
                auto fn = reinterpret_cast<fn_t>(andes_flow_segment_table<TaskPath, InitialArgsTuple>()[Index / flow_segment]);
                return fn(this, output_args, dims, reducer, future, carry, parent_reducer, is_first, args_out, mem);
            } else {
#ifdef ANDES_SEGMENT_STRICT
                static_assert(Index == ~size_t(0), "flow segment boundary: argument/dims type prediction mismatch");
#endif
                return createNextTask_direct<Index, InitialArgsTuple>(output_args, dims, reducer, future, carry, parent_reducer, is_first, args_out, mem);
            }
        } else {
            return createNextTask_direct<Index, InitialArgsTuple>(output_args, dims, reducer, future, carry, parent_reducer, is_first, args_out, mem);
        }
    }

    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs, uint32_t N_DIMS>
    __device__ GpuTaskBase* createNextTask_direct(ArgPack<OutputArgs...> output_args, DIMS<N_DIMS> dims, ReducerMetadataBase* reducer, void* future, void* carry, ReducerMetadataBase* parent_reducer, bool is_first, void** args_out = nullptr, void* mem_hint = nullptr) {
        static_assert(Index < fused_groups_type::size(), "Task index out of bounds");
        if constexpr (Index == 0 && segment_count > 1)
            fill_segment_table<InitialArgsTuple>(std::make_index_sequence<segment_count>{});

        auto current_fused_group = fused_groups.template get<Index>();
        auto holder_chain = HolderChain(current_fused_group);

        // Extract block_size from first holder
        constexpr uint32_t BlockSize = std::decay_t<decltype(holder_chain.holders.template get<0>())>::block_size;

        using task_type = FlowTask<TaskPath, Index, decltype(holder_chain), N_DIMS, BlockSize, InitialArgsTuple, OutputArgs...>;

        andes_assert(andes::is_global_allocator_init(), "Allocator not initialized\n");

        // mem_hint: a caller-owned slot (ANDES_STAGE_CHAIN's per-TaskPath chain slot);
        // used when the task fits, else the task is heap-allocated as usual.
        const bool in_slot = mem_hint != nullptr && sizeof(task_type) <= ANDES_CHAIN_SLOT_BYTES;
        void* mem = in_slot ? mem_hint : andes::global_malloc_fused(sizeof(task_type));  // bulk continuation task: device-first, host-overflow (no device atomics on it)

        andes_assert(mem != nullptr, "global_malloc returned nullptr for FlowTask (createNextTask Index=", Index, ", sizeof=", sizeof(task_type), "); allocator likely exhausted\n");
        auto* task = new(mem) task_type(holder_chain, output_args, this, dims, dims.get_size());

        // Verify task_path_ptr was written correctly
        andes_assert(task->task_path_ptr == this,
            "task_path_ptr mismatch after FlowTask construction (Index=", Index,
            ", expected this=", (uintptr_t)this,
            ", got task->task_path_ptr=", (uintptr_t)task->task_path_ptr,
            "); sizeof(task_type)=", sizeof(task_type),
            ", holder_chain_offset=", (uintptr_t)&task->holder_chain - (uintptr_t)task,
            ", args_offset=", (uintptr_t)&task->args - (uintptr_t)task,
            ", tp_offset=", (uintptr_t)&task->task_path_ptr - (uintptr_t)task, "\n");

        // Pass reducer, future, carry, and parent_reducer to child task
        task->reducer_ptr = reducer;
        task->future_ptr = future;
        task->carry_ptr = carry;
        task->parent_reducer_ptr = parent_reducer;
        task->is_first = is_first;
        if (in_slot) task->is_embedded = true;   // the slot owner releases it; never global_free'd

        if (args_out) *args_out = &task->args;

        return task;
    }

    // Non-virtual template method for getting next task with specific index and arguments
    template<size_t GroupIndex, uint32_t N_DIMS = 1, typename... Args>
    __device__ GpuTaskBase* getNextTask(ArgPack<Args...> input_args, DIMS<N_DIMS> dims, bool is_first) {
        static_assert(GroupIndex < fused_groups.size(), "Group index out of bounds");
        if constexpr (GroupIndex == 0 && segment_count > 1)
            fill_segment_table<CudaTuple<Args...>>(std::make_index_sequence<segment_count>{});
        
        auto current_fused_group = fused_groups.template get<GroupIndex>();
        auto holder_chain = HolderChain(current_fused_group);
        
        // Extract block_size from first holder
        constexpr uint32_t BlockSize = std::decay_t<decltype(holder_chain.holders.template get<0>())>::block_size;

        // InitialArgsTuple is CudaTuple<Args...>, Args... are the actual task input types
        using task_type = FlowTask<TaskPath, GroupIndex, decltype(holder_chain), N_DIMS, BlockSize, CudaTuple<Args...>, Args...>;
        
        andes_assert(andes::is_global_allocator_init(), "Allocator not initialized\n");

        void* mem = andes::global_malloc_fused(sizeof(task_type));  // bulk continuation task: device-first, host-overflow (no device atomics on it)

        andes_assert(mem != nullptr, "global_malloc returned nullptr for FlowTask (getNextTask GroupIndex=", GroupIndex, ", sizeof=", sizeof(task_type), "); allocator likely exhausted\n");
        auto* task = new(mem) task_type(holder_chain, input_args, this, dims, dims.get_size());
        
        // Initialize to nullptr (this is for standalone usage without futures/reducers)
        task->reducer_ptr = nullptr;
        task->future_ptr = nullptr;
        task->is_first = is_first;
        
        return task;
    }

    __host__ __device__ constexpr size_t size() const {
        return fused_groups_type::size();
    }
    
    __device__ void destroy() override {
        // Cleanup if needed
    }
    
    __host__ __device__ auto get_fused_groups() const {
        return fused_groups;
    }
    
    template<size_t GroupIndex>
    __host__ __device__ auto get_group() const {
        return fused_groups.template get<GroupIndex>();
    }
};

// Factory function to create TaskPath from flow
// ExecutorType defaults to void* for tests that don't use executor
template<typename FlowType, typename ExecutorType = void>
__host__ auto make_task_path(FlowType flow) {
    return TaskPath<FlowType, ExecutorType>(flow);
}

} // namespace andes

// ============================================================================
// Out-of-line implementations of flow methods that depend on TaskPath
// and metadata_segments types (not visible inside flow.cuh)
// ============================================================================
namespace andes {

// flow::submit() — device-side fire-and-forget with submit-or-defer
template<typename ExecutorType, typename... Holders>
template<typename... Args>
__device__ void flow<ExecutorType, Holders...>::submit(uint32_t round, Args... args) {
    using FlowType = flow<ExecutorType, Holders...>;
    using TaskPathType = TaskPath<FlowType, ExecutorType>;
    using chain_type = decltype(std::declval<FlowType>().to_chain());
    using injected_type = typename ApplyMetadataInjectionToTuple<chain_type>::type;

    auto injected = ConstructInjectedTuple<chain_type, injected_type>::construct_device(this->to_chain());

    // TaskPath must outlive the tasks that reference it — allocate on device heap
    void* mem = andes::global_malloc(sizeof(TaskPathType));
    andes_assert(mem != nullptr, "flow::submit: failed to allocate TaskPath\n");
    auto* path = new(mem) TaskPathType(injected, executor, round);
    andes::register_framework_alloc(mem);

    auto* task = path->template getNextTask<0>(make_arg_pack(args...), DIMS<1>(1), true);
    if (task) {
        __threadfence();
        // Device-side inline only runs the group with the single calling thread,
        // so it is restricted to block_size==1 groups. A block>1 Group 0 falls
        // back to a normal round (it needs block_size cooperating threads, which
        // only the host-launched submit_with_future_kernel can provide).
        if constexpr (TaskPathType::first_group_inline_safe &&
                      TaskPathType::first_group_block_size == 1) {
            // Group 0 is a 1-thread BUILD_METADATA + FOR_EACH chain — run it inline
            // here instead of going through a queue round when the task is ready
            // now.  The for_each handler will submit Group 1 directly with the
            // correct n_threads_in_task.  When the task has unresolved future
            // inputs we still defer it — running early would dereference them.
            //
            // flow::submit() is fire-and-forget and is conventionally invoked by a
            // single thread (e.g. inside `if (is_first)`); allocating one TaskPath
            // via global_malloc above only makes sense in that context.  We use the
            // no-sync smem_allocator constructor so the inline run does not issue a
            // block-wide barrier that would deadlock when this site is reached by
            // only one thread of a wider parent task.
            if (task->ready()) {
                // first_group_inline_safe guarantees no Group 0 holder calls
                // ctx.allocate(), so we pass a null-sentinel smem_allocator —
                // no __shared__ scratch, no header init.  An unexpected
                // ctx.allocate() trips the null assertion in smem_allocator.
                smem_allocator null_alloc(smem_allocator_null);
                task->run(null_alloc, round, 0, 0);
                andes::global_free(task);
            } else {
                executor->defer(task);
            }
        } else {
            if (task->ready()) {
                executor->submit(task, round);
            } else {
                executor->defer(task);
            }
        }
    }
}

// flow::device_finalize() — allocate TaskPath on device, return handle
template<typename ExecutorType, typename... Holders>
__device__ auto flow<ExecutorType, Holders...>::device_finalize()
    -> DeviceFinalizedFlow<flow<ExecutorType, Holders...>, ExecutorType>
{
    using FlowType = flow<ExecutorType, Holders...>;
    using TaskPathType = TaskPath<FlowType, ExecutorType>;
    using chain_type = decltype(std::declval<FlowType>().to_chain());
    using injected_type = typename ApplyMetadataInjectionToTuple<chain_type>::type;

    auto injected = ConstructInjectedTuple<chain_type, injected_type>::construct_device(this->to_chain());
    void* mem = andes::global_malloc(sizeof(TaskPathType));
    andes_assert(mem != nullptr, "device_finalize: failed to allocate TaskPath\n");
    auto* tp = new(mem) TaskPathType(injected, executor, 0);
    andes::register_framework_alloc(mem);
    return DeviceFinalizedFlow<FlowType, ExecutorType>{tp, executor};
}

} // namespace andes

#endif // andes_TASK_PATH_CUH
