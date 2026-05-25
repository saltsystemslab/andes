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
#define andes_TASK_PATH_CUH

#include <andes/core/task_path_base.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/task.cuh>
#include <andes/core/recurse_task.cuh>
#include <andes/core/metadata_segments.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/dims.cuh>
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
        using PrevGroup = typename std::tuple_element<Idx - 1, FusedTuple>::type;
        
        using PrevTuple = typename ExtractTypes<PrevGroup>::tuple_type;
        static constexpr size_t last_idx = PrevGroup::size() - 1;
        using LastHolder = typename std::tuple_element<last_idx, PrevTuple>::type;
        
        static constexpr uint32_t value = 
            (LastHolder::operation == operator_type::FOR_EACH) 
            ? GetForEachNDims<LastHolder>::value 
            : 1;
    };
    
    static constexpr uint32_t value = Helper<TaskIndex>::value;
};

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
            andes::register_framework_alloc(mem);
        } else {
            *out_ptr = nullptr;
        }
    }
}

} // anonymous namespace

template<typename FlowType, typename ExecutorType>
class TaskPath : public TaskPathBase {
public:
    using flow_type = FlowType;  // Expose for type computation
    using executor_type = ExecutorType;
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
        using FirstHolder = std::decay_t<decltype(std::declval<Group0>().template get<0>())>;
        if constexpr (FirstHolder::block_size != 1) return false;
        constexpr size_t last_idx = Group0::size() - 1;
        using LastHolder = std::decay_t<decltype(std::declval<Group0>().template get<last_idx>())>;
        return LastHolder::operation == operator_type::FOR_EACH;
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
            return H::block_size == 1;
        } else if constexpr (H::operation == operator_type::FOR_EACH) {
            if constexpr (requires { H::may_smem_alloc; }) {
                return H::block_size == 1 && !H::may_smem_alloc;
            } else {
                return H::block_size == 1;
            }
        } else {
            return false;
        }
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
                std::make_index_sequence<Group0::size()>{});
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

        static constexpr uint32_t block_size = FlowTaskType::block_size;

        __device__ void* allocate(uint32_t n_bytes) {
            return shared_allocator.allocate(n_bytes);
        }

        template<typename Group>
        __device__ void* allocate(uint32_t n_bytes, Group& team) {
            void* ptr = nullptr;
            if (team.thread_rank() == 0) {
                ptr = shared_allocator.allocate(n_bytes);
            }
            ptr = team.shfl(ptr, 0);
            return ptr;
        }

        template <typename T>
        __device__ void defer_free(T * allocation){
            executor->defer_free((void *) allocation);
        };
        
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
                if constexpr (!std::is_same_v<ExecutorType, void>) {
                    executor->submit(next, round);
                }
            }
        }
        
        // Kill the current task — prevents downstream operations from running
        __device__ void kill_task() {
            filter_passed = false;
        }

        // ─── subtask() — locked to .recurse() ─────────────────────────
        //
        // The real `subtask(...)` implementations live on RecurseContext
        // (defined below; inherits from this class). The framework only
        // hands the user a RecurseContext when entering a `.recurse()`
        // functor; every other operator's user functor sees the bare
        // TaskPathContext.
        //
        // The pair of declarations below exist purely for diagnostics:
        // they ensure that calling `ctx.subtask(...)` from a
        // transform/filter/reduce/etc. body produces an explanatory
        // compile-time error rather than the much terser
        // "'subtask' is not a member of TaskPathContext<...>".
        //
        // Mechanism: the bodies static_assert on a value that depends on
        // the call's template parameter, so the assertion fires only
        // when the function is *odr-used* (actually called). SFINAE/
        // decltype probes that don't evaluate the call (e.g. trait
        // detection) instantiate only the signature, not the body, and
        // therefore don't trigger the message — leaving the trait
        // machinery free to detect membership without breaking the
        // build.
        template<typename T> static constexpr bool subtask_outside_recurse = false;

        template<typename F, typename... SubArgs>
        __device__ void subtask(F /*func*/, SubArgs... /*sub_args*/) {
            static_assert(subtask_outside_recurse<F>,
                "ctx.subtask(...) can only be called from inside a "
                ".recurse() functor. Move the call into a "
                ".recurse([] __device__ (auto& ctx, ...){ "
                "ctx.subtask(...); }) stage, or — if you don't need "
                "recursive task spawning — use .for_each() / .subflow() "
                "instead.");
        }

        template<uint32_t M, typename F, typename... SubArgs>
        __device__ void subtask(DIMS<M> /*sub_dims*/, F /*func*/, SubArgs... /*sub_args*/) {
            static_assert(subtask_outside_recurse<F>,
                "ctx.subtask(DIMS<>, ...) can only be called from "
                "inside a .recurse() functor. Move the call into a "
                ".recurse([] __device__ (auto& ctx, ...){ "
                "ctx.subtask(DIMS<>{...}, ...); }) stage.");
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

        template <typename T>
        __device__ LocalVector<T> * get_shared_vector(uint32_t default_capacity){

            auto block_team = get_block_team();

            LocalVector<T> * vector;

            //first thread in the block
            if (block_id == 0){

                void* mem = shared_allocator.allocate(sizeof(LocalVector<T>));
                vector = new(mem) LocalVector<T>();

            }

            vector = block_team.shfl(vector, 0);
            
            return vector;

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
    template<typename FlowTaskType>
    struct RecurseContext : TaskPathContext<FlowTaskType> {
        using base = TaskPathContext<FlowTaskType>;
        using base::base;

        // Slice-copy from a base TaskPathContext. Used by the framework
        // to lift a regular ctx into a recurse-flavoured one for the
        // duration of a recurse functor invocation.
        __device__ explicit RecurseContext(const base& b) : base(b) {}

        // Single-thread recursive subtask.
        template<typename F, typename... SubArgs>
        __device__ void subtask(F func, SubArgs... sub_args) {
            if constexpr (!std::is_void_v<FlowTaskType> && !std::is_same_v<ExecutorType, void>) {
                constexpr size_t continuation = FlowTaskType::task_index + 1;
                using TP = typename FlowTaskType::task_path_type;
                using IAT = typename FlowTaskType::initial_args_tuple;

                auto arg_pack = make_arg_pack(sub_args...);
                using TaskType = RecurseTask<TP, continuation, IAT, ExecutorType, 1, base::block_size, F, SubArgs...>;

                void* mem = global_malloc(sizeof(TaskType));
                andes_assert(mem != nullptr, "Failed to allocate RecurseTask\n");

                auto* new_task = new (mem) TaskType(
                    this->current_task->task_path_ptr, this->executor, func, arg_pack, DIMS<1>(1));
                new_task->reducer_ptr        = this->current_task->reducer_ptr;
                new_task->parent_reducer_ptr = this->current_task->reducer_ptr;
                new_task->future_ptr         = this->current_task->future_ptr;
                new_task->carry_ptr          = this->current_task->carry_ptr;

                __threadfence();
                this->executor->submit(new_task, this->round);
            }
        }

        // Multi-thread recursive subtask with explicit DIMS.
        template<uint32_t M, typename F, typename... SubArgs>
        __device__ void subtask(DIMS<M> sub_dims, F func, SubArgs... sub_args) {
            if constexpr (!std::is_void_v<FlowTaskType> && !std::is_same_v<ExecutorType, void>) {
                constexpr size_t continuation = FlowTaskType::task_index + 1;
                using TP = typename FlowTaskType::task_path_type;
                using IAT = typename FlowTaskType::initial_args_tuple;

                auto arg_pack = make_arg_pack(sub_args...);
                using TaskType = RecurseTask<TP, continuation, IAT, ExecutorType, M, base::block_size, F, SubArgs...>;

                void* mem = global_malloc(sizeof(TaskType));
                andes_assert(mem != nullptr, "Failed to allocate RecurseTask\n");

                auto* new_task = new (mem) TaskType(
                    this->current_task->task_path_ptr, this->executor, func, arg_pack, sub_dims);
                new_task->reducer_ptr        = this->current_task->reducer_ptr;
                new_task->parent_reducer_ptr = this->current_task->reducer_ptr;
                new_task->future_ptr         = this->current_task->future_ptr;
                new_task->carry_ptr          = this->current_task->carry_ptr;

                __threadfence();
                this->executor->submit(new_task, this->round);
            }
        }
    };

    // Build a RecurseContext directly (used by RecurseTask::run, which
    // doesn't first build a TaskPathContext).
    template<typename FlowTaskType>
    __device__ auto make_recurse_context(FlowTaskType* task, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) {
        auto base = make_context(task, allocator, round, tid, block_id);
        return RecurseContext<FlowTaskType>{base};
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
                auto* taskpath_ptr = finalized.create_device_taskpath();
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
    __device__ GpuTaskBase* createNextTask(ArgPack<OutputArgs...> output_args, ReducerMetadataBase* reducer, void* future, void* carry, ReducerMetadataBase* parent_reducer, bool is_first, void** args_out = nullptr) {
        constexpr uint32_t N_DIMS = ComputeTaskNDims<fused_groups_type, Index>::value;
        auto dims = make_default_dims<N_DIMS>();
        return createNextTask<Index, InitialArgsTuple>(output_args, dims, reducer, future, carry, parent_reducer, is_first, args_out);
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
    
    // Map fused group index to starting holder index in injected chain
    template<size_t GroupIdx>
    struct GetInjectedStartIndex {
        template<size_t Idx, size_t HolderIdx, typename = void>
        struct Impl { static constexpr size_t value = HolderIdx; };
        
        template<size_t Idx, size_t HolderIdx>
        struct Impl<Idx, HolderIdx, std::enable_if_t<(Idx < GroupIdx)>> {
            using group = std::decay_t<decltype(std::declval<fused_groups_type>().template get<Idx>())>;
            static constexpr size_t value = Impl<Idx + 1, HolderIdx + group::size()>::value;
        };
        
        static constexpr size_t value = Impl<0, 0>::value;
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
    
    // Generic: create task with N_DIMS dimensions (N_DIMS deduced from dims argument)
    template<size_t Index, typename InitialArgsTuple, typename... OutputArgs, uint32_t N_DIMS>
    __device__ GpuTaskBase* createNextTask(ArgPack<OutputArgs...> output_args, DIMS<N_DIMS> dims, ReducerMetadataBase* reducer, void* future, void* carry, ReducerMetadataBase* parent_reducer, bool is_first, void** args_out = nullptr) {
        static_assert(Index < fused_groups_type::size(), "Task index out of bounds");
        
        auto current_fused_group = fused_groups.template get<Index>();
        auto holder_chain = HolderChain(current_fused_group);
        
        // Extract block_size from first holder
        constexpr uint32_t BlockSize = std::decay_t<decltype(holder_chain.holders.template get<0>())>::block_size;

        using task_type = FlowTask<TaskPath, Index, decltype(holder_chain), N_DIMS, BlockSize, InitialArgsTuple, OutputArgs...>;
        
        andes_assert(andes::is_global_allocator_init(), "Allocator not initialized\n");

        void* mem = andes::global_malloc(sizeof(task_type));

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
        
        if (args_out) *args_out = &task->args;
        
        return task;
    }

    // Non-virtual template method for getting next task with specific index and arguments
    template<size_t GroupIndex, uint32_t N_DIMS = 1, typename... Args>
    __device__ GpuTaskBase* getNextTask(ArgPack<Args...> input_args, DIMS<N_DIMS> dims, bool is_first) {
        static_assert(GroupIndex < fused_groups.size(), "Group index out of bounds");
        
        auto current_fused_group = fused_groups.template get<GroupIndex>();
        auto holder_chain = HolderChain(current_fused_group);
        
        // Extract block_size from first holder
        constexpr uint32_t BlockSize = std::decay_t<decltype(holder_chain.holders.template get<0>())>::block_size;

        // InitialArgsTuple is CudaTuple<Args...>, Args... are the actual task input types
        using task_type = FlowTask<TaskPath, GroupIndex, decltype(holder_chain), N_DIMS, BlockSize, CudaTuple<Args...>, Args...>;
        
        andes_assert(andes::is_global_allocator_init(), "Allocator not initialized\n");

        void* mem = andes::global_malloc(sizeof(task_type));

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
        if constexpr (TaskPathType::first_group_inline_safe) {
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
