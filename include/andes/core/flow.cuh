// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file flow.cuh
 * @brief Core flow building and chaining functionality for GPU-accelerated functional programming
 * 
 * This file contains the main Flow class and related types for building GPU-accelerated
 * functional programming flows with automatic task fusion and asynchronous execution.
 * 
 * @section flow_overview Flow System Overview
 * 
 * The andes flow system enables functional programming patterns on GPU with:
 * - **Automatic Task Fusion**: Multiple operations fused into single GPU kernels
 * - **Type-Safe Chaining**: Compile-time type checking of operation compatibility
 * - **Asynchronous Execution**: Non-blocking GPU task execution with futures
 * - **Zero-Overhead Abstraction**: All flow building happens at compile time
 * 
 * @section flow_operators Flow Operators
 * 
 * @subsection op_transform transform()
 * 
 * **Purpose**: Apply a function to transform each input value.
 * 
 * **Signature**:
 * ```cpp
 * template<typename Func>
 * auto transform(Func func)
 * ```
 * 
 * **Behavior**:
 * - Applies `func` to each input value
 * - Automatically unwraps CudaTuple arguments
 * - Must return CudaTuple (use wrap() helper)
 * - Can produce single or multiple output values
 * - Fusable with adjacent operations
 * 
 * **Example**:
 * ```cpp
 * // Simple transformation
 * struct AddOne {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
 *         return wrap(x + 1);
 *     }
 * };
 * 
 * auto flow1 = flow(executor).transform(AddOne{});
 * 
 * // Multi-value output
 * struct SplitValue {
 *     template<typename Context>
 *     __device__ CudaTuple<int, float> operator()(Context& ctx, int x) const {
 *         return wrap(x, x * 2.0f);
 *     }
 * };
 * 
 * auto flow2 = flow(executor).transform(SplitValue{});
 * 
 * // Chained transformations (automatically fused)
 * struct MultiplyTwo {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
 *         return wrap(x * 2);
 *     }
 * };
 * 
 * auto flow3 = flow(executor)
 *     .transform(AddOne{})
 *     .transform(MultiplyTwo{});
 * ```
 * 
 * **Parallel Execution**:
 * ```cpp
 * // Execute with block size of 256 threads
 * auto flow4 = flow(executor)
 *     .transform(op(AddOne{}).block<256>());
 * 
 * // Or use .block() after the operation
 * auto flow5 = flow(executor)
 *     .transform(AddOne{})
 *     .block<256>();
 * ```
 * 
 * @subsection op_filter filter()
 * 
 * **Purpose**: Conditionally pass values through based on a predicate.
 * 
 * **Signature**:
 * ```cpp
 * template<typename Func>
 * auto filter(Func predicate)
 * ```
 * 
 * **Behavior**:
 * - Evaluates `predicate` for each input
 * - If true, passes value to next operation
 * - If false, terminates flow for that value
 * - Fusable with adjacent operations
 * 
 * **Example**:
 * ```cpp
 * // Keep only even numbers
 * struct IsEven {
 *     template<typename Context>
 *     __device__ bool operator()(Context& ctx, int x) const {
 *         return x % 2 == 0;
 *     }
 * };
 * 
 * auto flow1 = flow(executor)
 *     .transform(AddOne{})
 *     .filter(IsEven{})
 *     .transform(MultiplyTwo{});
 * 
 * // Range check
 * struct InRange {
 *     template<typename Context>
 *     __device__ bool operator()(Context& ctx, int x) const {
 *         return x > 0 && x < 100;
 *     }
 * };
 * 
 * auto flow2 = flow(executor).filter(InRange{});
 * ```
 * 
 * @subsection op_reduce reduce()
 * 
 * **Purpose**: Parallel reduction to combine multiple values into one.
 * 
 * **Signature**:
 * ```cpp
 * template<typename ReducerType>
 * auto reduce(ReducerType reducer)
 * ```
 * 
 * **Behavior**:
 * - Applies reducer to combine all values in parallel
 * - Uses atomic operations for thread-safe aggregation
 * - Automatically extracts final result
 * - Not fusable (creates task boundary)
 * 
 * **Example**:
 * ```cpp
 * // Sum reducer
 * struct SumReducer : ReducerBase<SumReducer, int> {
 *     __device__ void aggregate(int* acc, int value) {
 *         atomicAdd(acc, value);
 *     }
 *     __device__ int get_result() const { return accumulator; }
 *     __device__ static int default_value() { return 0; }
 * };
 * 
 * // Use in flow
 * auto flow1 = flow(executor)
 *     .transform([](auto& ctx, int x) { return x * 2; })
 *     .reduce(SumReducer{});  // Sums all transformed values
 * 
 * // With parallel blocks
 * auto flow2 = flow(executor)
 *     .transform([](auto& ctx, int x) { return x * 2; })
 *     .reduce(op(SumReducer{}).block<256>());
 * ```
 * 
 * @subsection op_for_each for_each()
 * 
 * **Purpose**: Spawn multiple parallel tasks based on dimensions returned by functor.
 * 
 * **Signature**:
 * ```cpp
 * template<typename Func>
 * auto for_each(Func func)
 * ```
 * 
 * **Behavior**:
 * - Functor returns DIMS<N>(...) specifying iteration dimensions
 * - Spawns parallel tasks for each coordinate in the dimensions
 * - Subsequent operations receive coordinates via `ctx.get_coords()`
 * - Not fusable (creates task boundary)
 * 
 * **Example**:
 * ```cpp
 * // Spawn 2x2 grid of tasks
 * struct Spawn2x2 {
 *     template<typename Context>
 *     __device__ auto operator()(Context& ctx, int input) const {
 *         return DIMS<2>(2, 2);  // 2D: 2 rows × 2 columns
 *     }
 * };
 * 
 * // Process each coordinate
 * struct ProcessCoord {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
 *         auto coords = ctx.get_coords();
 *         uint64_t x = coords[0];
 *         uint64_t y = coords[1];
 *         return wrap(static_cast<int>(x + y + input));
 *     }
 * };
 * 
 * auto flow1 = flow(executor)
 *     .for_each(Spawn2x2{})
 *     .transform(ProcessCoord{});
 * 
 * // Dynamic dimensions based on input
 * struct SpawnN {
 *     template<typename Context>
 *     __device__ auto operator()(Context& ctx, uint64_t n) const {
 *         return DIMS<1>(n);  // 1D: spawn n tasks
 *     }
 * };
 * ```
 * 
 * @subsection op_aggregate aggregate()
 * 
 * **Purpose**: Collect multiple values into a ConcurrentVector (created automatically).
 * 
 * **Signature**:
 * ```cpp
 * template<typename Func>
 * auto aggregate(Func aggregator)
 * ```
 * 
 * **Behavior**:
 * - Creates ConcurrentVector automatically
 * - Passes vector pointer to next operation
 * - Thread-safe insertion
 * - Not fusable (creates task boundary)
 * 
 * **Example**:
 * ```cpp
 * struct PassThrough {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
 *         return wrap(x);
 *     }
 * };
 * 
 * struct PrintVectorSize {
 *     template<typename Context, typename Vector>
 *     __device__ CudaTuple<> operator()(Context& ctx, Vector* vec) const {
 *         printf("Vector size: %lu\n", vec->size());
 *         return wrap();
 *     }
 * };
 * 
 * auto my_flow = flow(executor)
 *     .transform(PassThrough{})
 *     .aggregate(PassThrough{})  // Collects into auto-created vector
 *     .transform(PrintVectorSize{});  // Receives vector pointer
 * ```
 * 
 * @subsection op_subflow subflow()
 * 
 * **Purpose**: Execute another flow asynchronously as a nested operation.
 * 
 * **Signature**:
 * ```cpp
 * template<typename SubFlowType>
 * auto subflow(SubFlowType sub_flow)
 * ```
 * 
 * **Behavior**:
 * - Launches sub_flow as separate asynchronous task
 * - Returns DeviceFuture pointer for result
 * - Enables parallel decomposition
 * - Not fusable (creates task boundary)
 * 
 * **Example**:
 * ```cpp
 * // Define subflow
 * auto sub = flow(executor)
 *     .transform(AddOne{})
 *     .transform(MultiplyByTwo{});
 * 
 * // Use in parent flow
 * struct CaptureResult {
 *     int* result_ptr;
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
 *         *result_ptr = x;
 *         return wrap(x);
 *     }
 * };
 * 
 * auto parent = flow(executor)
 *     .subflow(sub)  // Returns future
 *     .transform(CaptureResult{d_result});
 * 
 * auto finalized = parent.finalize();
 * finalized.submit(5);  // Input: 5 -> (5+1)*2 = 12
 * ```
 * ```
 * 
 * @subsection op_while_loop while_loop()
 * 
 * **Purpose**: Repeat a subflow while a condition is true.
 * 
 * **Signature**:
 * ```cpp
 * template<typename CondFunc, typename SubFlowType>
 * auto while_loop(CondFunc condition, SubFlowType body)
 * ```
 * 
 * **Behavior**:
 * - Evaluates `condition` before each iteration
 * - Executes `body` if condition is true
 * - Repeats until condition is false
 * - Not fusable (creates task boundary)
 * 
 * **Example**:
 * ```cpp
 * // Condition functor
 * struct LessThan100 {
 *     template<typename Context>
 *     __device__ bool operator()(Context& ctx, int x) const {
 *         return x < 100;
 *     }
 * };
 * 
 * // Loop body
 * auto body = flow(executor)
 *     .transform([](auto& ctx, int x) { return wrap(x * 2); });
 * 
 * // While loop
 * auto flow1 = flow(executor)
 *     .transform([](auto& ctx, int x) { return wrap(x + 1); })
 *     .while_loop(LessThan100{}, body);
 * ```
 * 
 * @section flow_modifiers Flow Modifiers
 * 
 * @subsection mod_block block<N>()
 * 
 * **Purpose**: Set the block size (threads per block) for the last operation.
 * 
 * **Example**:
 * ```cpp
 * auto flow1 = flow(executor)
 *     .transform([](auto& ctx, int x) { return wrap(x + 1); })
 *     .block<256>();  // Execute with 256 threads per block
 * ```
 * 
 * @subsection mod_tile get_tile_team<N>() (context API)
 *
 * **Purpose**: Get a sub-block cooperative-group tile from inside a functor.
 *
 * There is no `.tile<N>()` flow modifier — tiles are an *executor-side*
 * cooperative concern, not a flow shape. From any block-cooperative
 * functor, call `ctx.get_tile_team<N>()` to obtain a thread-block tile of
 * `N` threads partitioned off the current `ctx.get_block_team()`. `N` must
 * be a power-of-2 divisor of the active block size.
 *
 * **Example**:
 * ```cpp
 * struct TileMax {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int value) const {
 *         auto team = ctx.template get_tile_team<32>();
 *         int max_val = cooperative_groups::reduce(team, value,
 *                                          cooperative_groups::greater<int>());
 *         return wrap(max_val);
 *     }
 * };
 *
 * auto flow1 = flow(executor)
 *     .transform(TileMax{})
 *     .block<256>();
 * ```
 *
 * @section flow_execution Flow Execution
 * 
 * @subsection exec_finalize finalize()
 * 
 * **Purpose**: Prepare flow for execution without result retrieval.
 * 
 * **Example**:
 * ```cpp
 * auto my_flow = flow(executor)
 *     .transform(AddOne{})
 *     .transform(MultiplyTwo{});
 * 
 * auto finalized = my_flow.finalize();
 * finalized.submit(42);
 * executor->launch_tasks();
 * ```
 * 
 * @subsection exec_finalize_result finalize_with_result()
 * 
 * **Purpose**: Prepare flow for execution with result retrieval.
 * 
 * **Example**:
 * ```cpp
 * auto my_flow = flow(executor)
 *     .transform(AddOne{})
 *     .transform(MultiplyTwo{});
 * 
 * auto finalized = my_flow.finalize_with_result();
 * auto handle = finalized.submit(42);
 * executor->launch_tasks();
 * 
 * // Get result directly
 * int result = handle.get();  // Returns int directly: (42+1)*2 = 86
 * ```
 * 
 * @section flow_fusion Task Fusion
 * 
 * The flow system automatically fuses adjacent fusable operations into single GPU kernels:
 * 
 * ```cpp
 * // These three operations are fused into one kernel
 * auto fused = flow(executor)
 *     .transform(AddOne{})
 *     .filter(IsEven{})
 *     .transform(MultiplyTwo{});
 * ```
 * 
 * **Fusion Rules**:
 * - transform() and filter() are fusable
 * - reduce(), for_each(), aggregate(), subflow(), while_loop() are not fusable
 * - Operations must have matching block and tile sizes to fuse
 * 
 * @section flow_best_practices Best Practices
 * 
 * 1. **Maximize Fusion**: Chain transform/filter operations for better performance
 * 2. **Use Parallel Blocks**: Set appropriate block counts for large datasets
 * 3. **Minimize Subflows**: Each subflow creates overhead; use when needed for parallelism
 * 4. **Stateless Functors**: All functors must be stateless (no captures) for GPU execution
 * 5. **Type Safety**: Let the compiler catch type mismatches at compile time
 */

#ifndef andes_FLOW_CUH
#define andes_FLOW_CUH

#include <concepts>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/stop_token.cuh>
#include <andes/utils/pack_element.cuh>
#include <array>
#include <andes/utils/tuple.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/lambda_diagnostics.cuh>
#include <andes/utils/monad_traits.cuh>
#include <andes/operations/reduce.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/core/holder_chain.cuh>
#include <andes/core/group_stash.cuh>

// Ablation switch (see core/task_base.cuh): ANDES_FUSION=0 makes every operator
// non-fusable, so each holder becomes its own single-holder group / task.
#ifndef ANDES_FUSION
#define ANDES_FUSION 1
#endif

/// Trace print for fusion-group construction. Opt-in even under
/// ANDES_DEBUG, because build_fusion_groups / collect_fusable_impl run
/// inside every flow construction — at 10+ prints per call, a
/// 200 k-iter stress test (Bug11LegacyReducerStress) emits millions of
/// lines and turns the gtest suite output into noise. Set
/// -DANDES_DEBUG_PRINT_FUSION to bring it back when actually debugging
/// fusion shape.
/// Guarded against redefinition because task_path.cuh defines this
/// macro identically — both headers can land in the same TU.
#ifndef ANDES_DEBUG_PRINT
#if defined(ANDES_DEBUG) && defined(ANDES_DEBUG_PRINT_FUSION)
#define ANDES_DEBUG_PRINT(...) printf(__VA_ARGS__)
#else
#define ANDES_DEBUG_PRINT(...) ((void)0)
#endif
#endif

// Forward declarations
namespace andes {
    template<typename... ResultTypes>
    struct FinishFuture;
    
    template<typename... ResultTypes>
    struct DeviceFuture;

    // DeclaredSmem default lives HERE (first declaration); the definitions in
    // finalized_flow.cuh and the re-decls below must NOT repeat it.
    template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem = flow_smem_unset>
    class FinalizedFlow;

    template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem = flow_smem_unset>
    class FinalizedFlowWithResult;

    template<typename FlowType, typename ExecutorType>
    struct DeviceFinalizedFlow;
}

namespace andes {

/**
 * @brief Types of operations supported in flow chains
 * 
 * Each operation type has different execution semantics and fusion capabilities.
 */
enum class operator_type {
  TRANSFORM,                    ///< Element-wise transformation operation
  FILTER,                       ///< Conditional filtering operation
  REDUCE,                       ///< Parallel reduction operation
  DETERMINISTIC_REDUCE,         ///< Hyperreducer: ordered fold of per-strand views (serial-equivalent)
  DETERMINISTIC_AGGREGATE,      ///< Deterministic aggregate: per-leaf slot collection in spawn-index order
  EXTRACT_AGGREGATE_RESULT,     ///< Injected op that pulls the deterministic aggregate vector from metadata
  FOR_EACH,                     ///< Parallel iteration operation
  AGGREGATE,                    ///< Aggregation operation
  AGGREGATE_BY_KEY,             ///< Aggregate into hash table by key
  RECURSE,                      ///< Recursive operation
  BUILD_METADATA,               ///< Injected operation to build metadata before parallel ops
  EXTRACT_REDUCER_RESULT,       ///< Injected operation to extract result from reducer
  SUBFLOW,                      ///< Execute a subflow asynchronously with future
  WHILE_CONDITION,              ///< Check condition for while loop
  WHILE_BODY,                   ///< Execute body of while loop (subflow)
  AGGREGATE_PASSTHROUGH,        ///< Injected operation to pass aggregate vector to continuation
  CLOSE,                        ///< Synchronize and forward one thread's args
  CLOSE_PASSTHROUGH,            ///< Injected operation to clean up close metadata
  CARRY,                        ///< Store current args into carry_ptr
  READD,                        ///< Retrieve carried args and prepend to current args
  INIT_AGGREGATE_TABLE,         ///< Initialize aggregate_by_key hash table slots
  SET_TABLE_SIZE,               ///< Set capacity for aggregate_by_key table
  SPAWN_TABLE_INIT,             ///< Spawn tasks to initialize aggregate_by_key table
  DEVICE_SUBFLOW,               ///< User functor returns DeviceFuture* from device-constructed work
  WAVE,                          ///< Self-relaunching wavefront operation (bypasses executor rounds)
  FRONTIER,                      ///< Double-buffered frontier operation (bypasses executor rounds)
  UNWRAP_PRESENT,                ///< Exit a monadic chain: drops empties, hands through value_type
  UNWRAP_OR,                     ///< Exit a monadic chain: replaces empties with a stored default
  WRAP_IN,                       ///< Enter a monadic chain: wraps each value via M::pure()
  SCAN,                          ///< Prefix scan: downstream receives (exclusive_prefix, value)
  SORT,                          ///< Stable key sort: downstream receives (sorted_position, key)
  SORT_CMP,                      ///< Stable comparison sort: downstream receives (sorted_position, element...)
  REDUCE_BY_KEY                  ///< Hash reduce by key: downstream receives (key, reduced_value) per distinct key
};

/**
 * @brief Tag types identifying which context family an operator's functor receives.
 *
 * Every operator's functor is invoked with a `Context&` as its first argument,
 * but the concrete type — `TaskPathContext<...>`, `WaveContext<...>`,
 * `FrontierContext<...>` — is parameterized by flow-chain-dependent template
 * arguments that aren't visible at holder-definition time. These tag types
 * give users a machine-readable answer to "what *family* of context does this
 * operator use?" so they can SFINAE / `static_assert` on it without naming the
 * parameterized type.
 *
 * Each user-facing holder publishes a `context_tag` alias selecting one of:
 *
 *   - `task_path_context_tag`  — transform, filter, reduce, for_each,
 *                                 aggregate, aggregate_by_key, recurse,
 *                                 device_subflow, while_loop predicate
 *   - `wave_context_tag`       — wave (and multi_wave phases)
 *   - `frontier_context_tag`   — frontier
 *
 * Usage:
 * @code
 * template<typename Holder>
 * constexpr bool is_wave_op =
 *     std::is_same_v<typename Holder::context_tag, andes::wave_context_tag>;
 * @endcode
 */
struct task_path_context_tag {};
struct wave_context_tag {};
struct frontier_context_tag {};

/**
 * @brief Convert operator_type enum to string representation
 * 
 * @param op The operator type to convert
 * @return String name of the operator type
 */
__host__ __device__ inline const char* operator_type_to_string(operator_type op) {
    switch(op) {
        case operator_type::TRANSFORM: return "TRANSFORM";
        case operator_type::FILTER: return "FILTER";
        case operator_type::REDUCE: return "REDUCE";
        case operator_type::DETERMINISTIC_REDUCE: return "DETERMINISTIC_REDUCE";
        case operator_type::DETERMINISTIC_AGGREGATE: return "DETERMINISTIC_AGGREGATE";
        case operator_type::EXTRACT_AGGREGATE_RESULT: return "EXTRACT_AGGREGATE_RESULT";
        case operator_type::FOR_EACH: return "FOR_EACH";
        case operator_type::AGGREGATE: return "AGGREGATE";
        case operator_type::RECURSE: return "RECURSE";
        case operator_type::BUILD_METADATA: return "BUILD_METADATA";
        case operator_type::EXTRACT_REDUCER_RESULT: return "EXTRACT_REDUCER_RESULT";
        case operator_type::SUBFLOW: return "SUBFLOW";
        case operator_type::WHILE_CONDITION: return "WHILE_CONDITION";
        case operator_type::WHILE_BODY: return "WHILE_BODY";
        case operator_type::AGGREGATE_PASSTHROUGH: return "AGGREGATE_PASSTHROUGH";
        case operator_type::CLOSE: return "CLOSE";
        case operator_type::CLOSE_PASSTHROUGH: return "CLOSE_PASSTHROUGH";
        case operator_type::CARRY: return "CARRY";
        case operator_type::READD: return "READD";
        case operator_type::AGGREGATE_BY_KEY: return "AGGREGATE_BY_KEY";
        case operator_type::INIT_AGGREGATE_TABLE: return "INIT_AGGREGATE_TABLE";
        case operator_type::SET_TABLE_SIZE: return "SET_TABLE_SIZE";
        case operator_type::SPAWN_TABLE_INIT: return "SPAWN_TABLE_INIT";
        case operator_type::DEVICE_SUBFLOW: return "DEVICE_SUBFLOW";
        case operator_type::WAVE: return "WAVE";
        case operator_type::FRONTIER: return "FRONTIER";
        case operator_type::UNWRAP_PRESENT: return "UNWRAP_PRESENT";
        case operator_type::UNWRAP_OR: return "UNWRAP_OR";
        case operator_type::WRAP_IN: return "WRAP_IN";
        case operator_type::SCAN: return "SCAN";
        case operator_type::SORT: return "SORT";
        case operator_type::SORT_CMP: return "SORT_CMP";
        case operator_type::REDUCE_BY_KEY: return "REDUCE_BY_KEY";
        default: return "UNKNOWN";
    }
}

/**
 * @brief Metadata builder types for different parallel operations
 * 
 * Used to identify what metadata needs to be built before execution.
 */
enum class metadata_type {
  REDUCE,                  ///< Metadata for reduction operations
  DETERMINISTIC_REDUCE,    ///< Metadata for deterministic (ordered) reductions
  AGGREGATE,               ///< Metadata for aggregation operations
  DETERMINISTIC_AGGREGATE, ///< Metadata for deterministic (spawn-index ordered) aggregation
  AGGREGATE_BY_KEY,        ///< Metadata for aggregate by key operations
  FOR_EACH,                ///< Metadata for parallel iteration
  CLOSE                    ///< Metadata for close operation
};

/**
 * @brief Convert stateless lambda to function pointer for template storage
 * 
 * @tparam F Lambda or functor type
 * @param f The function to convert
 * @return Function pointer
 * 
 * @note The function must be stateless (no captures) to be stored in template parameters
 */
template<typename F>
constexpr auto to_function_pointer(F f) {
    static_assert(std::is_convertible_v<F, decltype(+f)>, 
                 "Function must be stateless (no captures) to be stored in template");
    return +f; // Convert stateless lambda to function pointer
}

/**
 * @brief Holder for stateless function operations in flow chains
 * 
 * Stores function as compile-time template parameter for zero runtime overhead.
 * All function holders are completely stateless and have zero size.
 * 
 * @tparam func Compile-time function pointer
 * @tparam op Operation type (TRANSFORM, FILTER, etc.)
 * @tparam can_fuse Whether this operation can be fused with adjacent operations
 */
template<auto func, const operator_type op, const bool can_fuse>
struct function_holder {
    using function_type = decltype(func);
    static constexpr operator_type operation = op;
    static constexpr bool fusable = can_fuse && (ANDES_FUSION != 0);
    static constexpr auto function = func;
    
    // No data members - completely stateless!
    
    /**
     * @brief Call the stored function with provided arguments
     * 
     * @tparam Args Argument types
     * @param args Arguments to forward to the function
     * @return Result of function call
     */
    template<typename... Args>
    __host__ __device__ constexpr static auto call(Args&&... args) {
        return func(std::forward<Args>(args)...);
    }
    
    /// Zero-size type constructor
    constexpr function_holder() = default;
};

/**
 * @brief Metadata builder holder injected before operations that need metadata
 * 
 * This holder is automatically injected into flow chains before operations like
 * REDUCE, AGGREGATE, and FOR_EACH that require metadata allocation.
 * 
 * @tparam MetaType Type of metadata to build
 * @tparam SlotIndex Compile-time slot in the metadata array
 * @tparam SourceIndex Index in original flow
 * @tparam ReducerType Type of reducer (for REDUCE operations)
 * @tparam BlockSize Block size for parallel operations
 */
template<metadata_type MetaType, size_t SlotIndex, size_t SourceIndex, typename ReducerType = void, uint32_t BlockSize = 1, bool GuaranteedFirst = false>
struct metadata_builder_holder {
    static constexpr operator_type operation = operator_type::BUILD_METADATA;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr metadata_type meta_type = MetaType;
    static constexpr size_t slot_index = SlotIndex;
    static constexpr size_t source_index = SourceIndex;  // Index in original flow
    static constexpr uint32_t block_size = BlockSize;
    static constexpr bool guaranteed_first = GuaranteedFirst;  // True if no thread-killing ops in segment
    
    /**
     * @brief Operator called during flow execution
     * 
     * @tparam Context Execution context type
     * @tparam Args Argument types
     * @param ctx Execution context
     * @param args Arguments (unused, metadata allocation handled in task.cuh)
     * 
     * @note Metadata allocation is handled in task.cuh BUILD_METADATA operation
     */
    template<typename Context, typename... Args>
    __device__ void operator()(Context& ctx, Args&&... args) const {
        // Metadata allocation is now handled in task.cuh BUILD_METADATA operation
        // This holder just marks where metadata should be built
    }
    
    constexpr metadata_builder_holder() = default;
};

/**
 * @brief Extract reducer result holder injected after REDUCE operations
 * 
 * Automatically extracts the final result from a reducer after parallel reduction completes.
 * 
 * @tparam ReducerType Type of the reducer
 * @tparam BlockSize Block size used in reduction
 */
template<typename ReducerType, uint32_t BlockSize = 1>
struct extract_reducer_result_holder {
    static constexpr operator_type operation = operator_type::EXTRACT_REDUCER_RESULT;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr uint32_t block_size = BlockSize;


    /// Helper to deduce result type from reducer
    template<typename T, typename = void>
    struct result_type_helper {
        using type = CudaTuple<int>;  // Fallback
    };
    
    template<typename T>
    struct result_type_helper<T, std::void_t<decltype(std::declval<T>().get_result())>> {
        using raw_result = decltype(std::declval<T>().get_result());
        // If result is already a CudaTuple, don't wrap it again
        using type = typename std::conditional<
            is_cuda_tuple<raw_result>::value,
            raw_result,
            CudaTuple<raw_result>
        >::type;
    };
    
    using result_type = typename result_type_helper<ReducerType>::type;
    
    /**
     * @brief Extract result from reducer metadata
     * 
     * @tparam Context Execution context type
     * @param ctx Execution context containing reducer metadata
     * @return Wrapped result value (or unwrapped if already CudaTuple)
     */
    template<typename Context>
    __device__ auto operator()(Context& ctx) const {
        auto* meta = static_cast<ReducerMetadata<ReducerType>*>(ctx.current_task->reducer_ptr);
        auto result = meta->reducer.get_result();

        // The reducer is done — free its metadata. `result` is a local copy
        // so it remains valid; any reducer that returns references into
        // `meta` would already break at this scope boundary anyway.
        ctx.current_task->reducer_ptr = nullptr;
        auto* chained = meta->chained_free_ptr;
        andes::global_free(meta);

        // Free any resource chained when this reducer's BUILD_METADATA ran
        // (e.g. AggregateByKeyMetadata + its hash table and value vectors).
        if (chained != nullptr) {
            chained->release_resources();
            andes::global_free(chained);
        }

        // If result is already a CudaTuple, return as-is; otherwise wrap it
        if constexpr (is_cuda_tuple<decltype(result)>::value) {
            return result;
        } else {
            return wrap(result);
        }
    }

    constexpr extract_reducer_result_holder() = default;
};

/**
 * @brief Injected continuation that pulls the deterministic aggregate vector
 *        from metadata and forwards it downstream.
 *
 * Type-erased at chain-construction time. The element type T is recovered
 * by the runtime handler in `task.cuh execute_chain` via a chain scan of
 * `flow_type_pairs`. For compile-time type tracing, the upstream
 * DETERMINISTIC_AGGREGATE holder's ComputeIntermediateResultImpl emits a
 * `CudaTuple<ConcurrentVector<T>*>` as its output, and this holder then
 * forwards those args unchanged — so downstream transforms see the vector
 * pointer at the expected position.
 */
template<uint32_t BlockSize = 1>
struct extract_aggregate_result_holder {
    static constexpr operator_type operation = operator_type::EXTRACT_AGGREGATE_RESULT;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr uint32_t block_size = BlockSize;

    constexpr extract_aggregate_result_holder() = default;
};

// Passthrough holder for aggregate continuation
template<uint32_t BlockSize = 1>
struct aggregate_passthrough_holder {
    static constexpr operator_type operation = operator_type::AGGREGATE_PASSTHROUGH;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr uint32_t block_size = BlockSize;


    template<typename VectorPtr>
    using result_type = CudaTuple<VectorPtr>;
    
    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    template<typename Context, typename VectorPtr>
    __device__ auto operator()(Context& ctx, VectorPtr vec) const {
        return wrap(vec);
    }
    
    constexpr aggregate_passthrough_holder() = default;
};

// Holder for close operation - synchronizes and forwards one thread's args
template<uint32_t BlockSize = 1>
struct close_holder {
    static constexpr operator_type operation = operator_type::CLOSE;
    static constexpr bool fusable = false;  // Not fusable - needs synchronization
    static constexpr uint32_t block_size = BlockSize;


    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    constexpr close_holder() = default;
};

// Passthrough holder for close continuation - cleans up metadata
template<uint32_t BlockSize = 1>
struct close_passthrough_holder {
    static constexpr operator_type operation = operator_type::CLOSE_PASSTHROUGH;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr uint32_t block_size = BlockSize;


    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    template<typename Context, typename... Args>
    __device__ auto operator()(Context& ctx, Args... args) const {
        // Clean up the close metadata
        if (ctx.current_task->reducer_ptr != nullptr) {
            andes::global_free(ctx.current_task->reducer_ptr);
            ctx.current_task->reducer_ptr = nullptr;
        }
        // Verify executor survived the free
        andes_assert(ctx.executor != nullptr, "CLOSE_PASSTHROUGH: ctx.executor became nullptr after freeing close metadata — the metadata's free likely overran into the context, or this task's context was reused after free\n");
        return wrap(args...);
    }
    
    constexpr close_passthrough_holder() = default;
};

// Holder for CARRY - lambda splits args into (carried, passthrough)
// carry_holder is just a tag; the actual CARRY uses lambda_holder<Lambda, operator_type::CARRY>
template<uint32_t BlockSize = 1>
struct carry_holder {
    static constexpr operator_type operation = operator_type::CARRY;
    static constexpr bool fusable = false;
    static constexpr uint32_t block_size = BlockSize;


    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    constexpr carry_holder() = default;
};

// Holder for READD - retrieves carried args and appends to current args
template<uint32_t BlockSize = 1>
struct readd_holder {
    static constexpr operator_type operation = operator_type::READD;
    static constexpr bool fusable = false;
    static constexpr uint32_t block_size = BlockSize;


    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    constexpr readd_holder() = default;
};

// Holder for FRONTIER — stores the recurse functor and a capacity functor
template<typename Lambda, typename CapacityFunctor, uint32_t BlockSize = 1, uint32_t Saturate = 0, uint32_t Grain = 1>
struct frontier_holder {
    static constexpr operator_type operation = operator_type::FRONTIER;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = BlockSize;
    using context_tag = frontier_context_tag;
    static constexpr uint32_t min_block = 0;
    static constexpr uint32_t max_block = 0;
    static constexpr bool is_tunable = false;
    // Undersaturation coarsening width (mirrors lambda_holder::saturate, but the
    // frontier comparison is INVERTED — coarsen when a round's width is BELOW W,
    // not above). 0 = off; 0xFFFFFFFF = auto (width < one GPU wave). Set via
    // .saturate<W>() / .saturate(). Fold-safety is the user's assertion.
    static constexpr uint32_t saturate = Saturate;
    // Board batching: each frontier thread processes `grain` contiguous entries,
    // so the controller launches grain× fewer blocks (amortizes per-entry
    // dispatch, matching a hand-rolled wavefront's GRAIN). 1 = one entry/thread.
    // Set via .grain<G>(). Applies to the block_size==1 path.
    static constexpr uint32_t grain = Grain;

    using lambda_type = Lambda;
    using capacity_functor_type = CapacityFunctor;

    Lambda lambda;
    CapacityFunctor capacity_func;

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;

    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;

    __host__ __device__ frontier_holder(Lambda f, CapacityFunctor cf) : lambda(f), capacity_func(cf) {}
};

// Multi-function wave building blocks (defined in core/wave.cuh).
template<typename... Fs> struct WavePhases;
template<typename... Sels> struct WaveCycle;
template<typename... Fs> __host__ __device__ WavePhases<Fs...> wave_phases(Fs... fs);

// Holder for WAVE — stores the wave functor and a selector functor
template<typename Lambda, typename Selector, uint32_t BlockSize = 1>
struct wave_holder {
    static constexpr operator_type operation = operator_type::WAVE;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = BlockSize;
    using context_tag = wave_context_tag;
    static constexpr uint32_t min_block = 0;
    static constexpr uint32_t max_block = 0;
    static constexpr bool is_tunable = false;

    using lambda_type = Lambda;
    using selector_type = Selector;

    Lambda lambda;
    Selector selector;

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;

    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;

    __host__ __device__ wave_holder(Lambda f, Selector s) : lambda(f), selector(s) {}
};

// Holder to set table size for aggregate_by_key
template<typename DimsFunctor, uint32_t BlockSize = 1>
struct set_table_size_holder {
    using DimsFunctor_t = DimsFunctor;

    static constexpr operator_type operation = operator_type::SET_TABLE_SIZE;
    static constexpr bool fusable = false;
    static constexpr uint32_t block_size = BlockSize;


    DimsFunctor lambda;
    
    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    constexpr set_table_size_holder(DimsFunctor df) : lambda(df) {}
};

template<typename F, uint32_t BlockSize = 1>
struct aggregate_by_key_holder {
    static constexpr operator_type operation = operator_type::AGGREGATE_BY_KEY;
    static constexpr bool fusable = false;
    static constexpr uint32_t block_size = BlockSize;
    using context_tag = task_path_context_tag;

    F lambda;

    // Monadic dispatch — same pattern as lambda_holder's aggregate path.
    // Single Maybe-shape arg → unwrap, then compute the lambda's KV pair.
    template<typename... Args>
    static constexpr bool lift_monadic_v =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;

    // For non-monadic: use the lambda's raw return type. For monadic: use
    // the return type from invoking with the unwrapped value (the chain's
    // hash table keys/values come from there).
    template<typename Ctx, typename... Args>
    struct result_dispatch_plain {
        using type = decltype(std::declval<F>()(std::declval<Ctx&>(), std::declval<Args>()...));
    };

    template<typename Ctx, typename... Args>
    struct result_dispatch_monadic {
        using type = CudaTuple<>;  // unreachable fallback for arity != 1
    };

    template<typename Ctx, typename M>
    struct result_dispatch_monadic<Ctx, M> {
        using inner_t = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<M>>>::value_type;
        using type = decltype(std::declval<F>()(std::declval<Ctx&>(), std::declval<inner_t>()));
    };

    template<typename Ctx, typename... Args>
    using result_type_with_args = typename std::conditional_t<
        lift_monadic_v<Args...>,
        result_dispatch_monadic<Ctx, Args...>,
        result_dispatch_plain<Ctx, Args...>
    >::type;

    constexpr aggregate_by_key_holder(F f) : lambda(f) {}
};

// Holder for initializing aggregate_by_key table buckets
template<size_t SourceIndex, uint32_t BlockSize = 1>
struct init_aggregate_table_holder {
    static constexpr operator_type operation = operator_type::INIT_AGGREGATE_TABLE;
    static constexpr bool fusable = false;
    static constexpr uint32_t block_size = BlockSize;
    static constexpr size_t source_index = SourceIndex;
    
    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    constexpr init_aggregate_table_holder() = default;
};

// Holder to spawn FOR_EACH for table initialization
template<size_t SourceIndex, uint32_t BlockSize = 1>
struct spawn_table_init_holder {
    static constexpr operator_type operation = operator_type::SPAWN_TABLE_INIT;
    static constexpr bool fusable = false;
    static constexpr uint32_t block_size = BlockSize;
    static constexpr size_t source_index = SourceIndex;
    
    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = CudaTuple<Args...>;
    
    constexpr spawn_table_init_holder() = default;
};

// Evaluator class for executing CudaTuple of lambda holders
template<typename... Holders>
class evaluator {
private:
    CudaTuple<Holders...> holders;
    bool passed_filter=true;
    
public:
    __host__ __device__ evaluator(CudaTuple<Holders...> h) : holders(h) {}
    
    // Execute the chain of operations
    template<typename ContextType, typename... Args>
    __host__ __device__ auto execute(ContextType& ctx, Args... args) {
        return execute_chain<0>(ctx, args...);
    }

    __host__ __device__ bool execution_succeeded(){
        return passed_filter;
    }
    
private:
    // Helper to unwrap CudaTuple and call execute_chain with its elements
    template<size_t Index, typename ContextType, typename... Ts, size_t... Is>
    __host__ __device__ auto execute_chain_unwrapped(ContextType& ctx, const CudaTuple<Ts...>& tuple, std::index_sequence<Is...>) {
        return execute_chain<Index>(ctx, tuple.template get<Is>()...);
    }

    // Recursive chain execution
    template<size_t Index, typename ContextType, typename... Args>
    __host__ __device__ auto execute_chain(ContextType& ctx, Args... args) {
        if constexpr (Index >= sizeof...(Holders)) {
            // End of chain - return final result
            return ::andes::make_tuple(args...); // Return CudaTuple of arguments

        } else {
            auto& current_holder = holders.template get<Index>();
            
            // Execute current operation based on its type
            if constexpr (current_holder.operation == operator_type::TRANSFORM) {
                auto result = current_holder.apply(ctx, args...);
                // Unwrap the result tuple and pass elements to next operation
                return execute_chain_unwrapped<Index + 1>(ctx, result, std::make_index_sequence<result.size()>{});
            }
            else if constexpr (current_holder.operation == operator_type::FILTER) {
                passed_filter = static_cast<bool>(current_holder.apply(ctx, args...));
                if (!passed_filter) {
                    // Filter failed - return early with empty/default result
                    using result_type = decltype(execute_chain<sizeof...(Holders)>(ctx, args...));
                    return result_type::make_empty();
                }
                return execute_chain<Index + 1>(ctx, args...);
            }
            else if constexpr (current_holder.operation == operator_type::REDUCE ||
                               current_holder.operation == operator_type::DETERMINISTIC_REDUCE) {
                // For reduce, first arg is accumulator, rest are data
                return ::andes::make_tuple(args...);
                // auto result = current_holder.apply(ctx, args...);
                // return execute_chain<Index + 1>(ctx, result);
            }
            else if constexpr (current_holder.operation == operator_type::FOR_EACH) {

                return ::andes::make_tuple(args...);
                // current_holder.apply(ctx, args...); // Side effects only
                // return execute_chain<Index + 1>(ctx, args...);
            }
            else if constexpr (current_holder.operation == operator_type::AGGREGATE) {
                return ::andes::make_tuple(args...);
                // auto result = current_holder.apply(ctx, args...);
                // return execute_chain<Index + 1>(ctx, result);
            }
            else if constexpr (current_holder.operation == operator_type::UNWRAP_OR
                               || current_holder.operation == operator_type::WRAP_IN) {
                // Pure value transformers — one-in, one-out, no filtering.
                // Mirrors TRANSFORM: apply, then re-unwrap the result tuple
                // into args for the next step.
                auto result = current_holder.apply(ctx, args...);
                return execute_chain_unwrapped<Index + 1>(ctx, result,
                    std::make_index_sequence<result.size()>{});
            }
            else if constexpr (current_holder.operation == operator_type::UNWRAP_PRESENT) {
                // Monadic exit: filter-and-extract. Args is expected to be a single
                // monadic value (e.g. Maybe<T>). On has_value() we continue with
                // *m (the inner T); on empty we short-circuit like FILTER's
                // no-pass path. Both branches must return the same deduced type,
                // so we name it once via decltype on the has_value() expression
                // (decltype is unevaluated — *m never actually runs on empty).
                static_assert(sizeof...(Args) == 1,
                    "unwrap_present requires exactly one monadic arg");
                auto unwrap_one = [&](auto& m) {
                    using final_type = decltype(execute_chain<Index + 1>(ctx, *m));
                    if (m.has_value()) {
                        return execute_chain<Index + 1>(ctx, *m);
                    } else {
                        passed_filter = false;
                        return final_type::make_empty();
                    }
                };
                return unwrap_one(args...);
            }
        }
    }
};

// Helper function to create evaluator from flow chain
template<typename... Holders>
__host__ __device__ auto make_evaluator(CudaTuple<Holders...> chain) {
    return evaluator<Holders...>(chain);
}

// Simple context type for flow operations
template<typename DataType>
struct FlowContext {
    DataType* data;
    size_t size;
    size_t thread_id;
    
    __host__ __device__ FlowContext(DataType* d, size_t s, size_t tid = 0) 
        : data(d), size(s), thread_id(tid) {}
    
    __host__ __device__ DataType& operator[](size_t idx) {
        return data[idx];
    }
    
    __host__ __device__ const DataType& operator[](size_t idx) const {
        return data[idx];
    }
};


namespace detail {
// .no_fuse() wraps the operation's functor in no_fuse_fn<F>: a transparent
// forwarder (same callability, same results) whose *type* marks the operation
// as isolated from fusion. Marking through the functor type rather than a new
// lambda_holder parameter keeps every lambda_holder specialization matching and
// survives the other modifiers (.block<N>() etc.), which carry the functor type.
template <typename F>
struct no_fuse_fn {
    F f;
    template <typename... A>
    __host__ __device__ auto operator()(A&&... a) const -> decltype(f(static_cast<A&&>(a)...)) {
        return f(static_cast<A&&>(a)...);
    }
};
template <typename T> struct is_no_fuse_fn : std::false_type {};
template <typename F> struct is_no_fuse_fn<no_fuse_fn<F>> : std::true_type {};

// Holder trait: true for an operation marked .no_fuse(). Holders without the
// member (function_holder, frontier/wave holders, ...) are never isolated.
template <typename H, typename = void> struct holder_no_fuse : std::false_type {};
template <typename H> struct holder_no_fuse<H, std::void_t<decltype(H::no_fuse)>> : std::bool_constant<H::no_fuse> {};
} // namespace detail

// ---- .partition_by<I>() / .partition_by<T>() --------------------------------
// One task per element of a flow argument: for_each(size of that argument) then
// a transform that replaces the argument with its element for this task. Every
// other argument is carried through unchanged.
namespace detail {
// Pick the argument by position...
template <size_t I>
struct partition_by_index {
    template <typename... A>
    static constexpr size_t index() {
        static_assert(I < sizeof...(A), "partition_by<I>(): I is past the last flow argument");
        return I;
    }
};
// ...or by type (exactly one argument may have that type, after decay).
template <typename T>
struct partition_by_type {
    template <typename... A>
    static constexpr size_t index() {
        constexpr bool m[] = {std::is_same_v<std::decay_t<A>, std::decay_t<T>>..., false};
        size_t n = 0, at = 0;
        for (size_t k = 0; k < sizeof...(A); ++k) if (m[k]) { ++n; at = k; }
        if (n != 1) return (size_t)-1;
        return at;
    }
};
template <size_t I, typename... A>
using partition_arg_t = pack_element_t<I, std::decay_t<A>...>;
template <typename C>
using partition_elem_t = std::decay_t<decltype(std::declval<const C&>()[(uint64_t)0])>;

template <size_t K, typename A0, typename... A>
__host__ __device__ __forceinline__ const auto& partition_get(const A0& a0, const A&... a) {
    if constexpr (K == 0) return a0;
    else return partition_get<K - 1>(a...);
}

template <size_t I, typename Seq, typename... A> struct partition_out;
template <size_t I, size_t... K, typename... A>
struct partition_out<I, std::index_sequence<K...>, A...> {
    using type = CudaTuple<std::conditional_t<K == I, partition_elem_t<partition_arg_t<I, A...>>,
                                              partition_arg_t<K, A...>>...>;
};

template <typename Sel, typename... A>
constexpr size_t partition_index() {
    constexpr size_t I = Sel::template index<A...>();
    static_assert(I != (size_t)-1,
                  "partition_by<T>(): exactly one flow argument must have type T; "
                  "none or several do (e.g. two List<int64_t, 1>). "
                  "Use partition_by<I>() to pick by position");
    return I == (size_t)-1 ? 0 : I;   // 0 after the assert: no follow-on errors
}

// for_each step: how many elements the chosen argument has.
template <typename Sel>
struct partition_size_fn {
    template <typename Ctx, typename... A>
    __device__ DIMS<1> operator()(Ctx&, const A&... a) const {
        constexpr size_t I = partition_index<Sel, A...>();
        return DIMS<1>((uint64_t)partition_get<I>(a...).size());
    }
};

// transform step: swap the chosen argument for element ctx.get_task_id().
template <typename Sel>
struct partition_pick_fn {
    template <typename Ctx, typename... A>
    __device__ auto operator()(Ctx& ctx, const A&... a) const
        -> typename partition_out<partition_index<Sel, A...>(), std::index_sequence_for<A...>, A...>::type {
        return pick(ctx.get_task_id(), std::index_sequence_for<A...>{}, a...);
    }
    template <size_t... K, typename... A>
    __device__ static auto pick(uint64_t tid, std::index_sequence<K...>, const A&... a)
        -> typename partition_out<partition_index<Sel, A...>(), std::index_sequence<K...>, A...>::type {
        constexpr size_t I = partition_index<Sel, A...>();
        using Out = typename partition_out<I, std::index_sequence<K...>, A...>::type;
        return Out(pick_one<K == I>(tid, partition_get<K>(a...))...);
    }
    template <bool Take, typename C>
    __device__ static auto pick_one(uint64_t tid, const C& c) {
        if constexpr (Take) return partition_elem_t<C>(c[tid]);
        else return c;
    }
};
}  // namespace detail

// Constexpr helpers for fusion checks
template<typename H1, typename H2>
constexpr bool can_fuse() {
    // .no_fuse() is a fusion barrier on either side: the marked op stays fusable
    // (so the scheduler treats its group like any transform/filter group, exactly
    // as a block-size boundary does) but never joins its neighbours.
    return H1::fusable && H2::fusable &&
           !detail::holder_no_fuse<H1>::value && !detail::holder_no_fuse<H2>::value &&
           H1::block_size == H2::block_size;
}

template<typename H1, typename H2>
constexpr bool sizes_match() {
    return H1::block_size == H2::block_size;
}

// Legacy type-based wrappers for compatibility
template<typename H1, typename H2>
struct CanFuse {
    static constexpr bool value = can_fuse<H1, H2>();
};

// Used only by the fusion grouping, to decide whether a non-fusable H2 may be
// absorbed into H1's group as its terminator: block sizes must match, and H2
// must not be marked .no_fuse() (an isolated op always gets its own task).
template<typename H1, typename H2>
struct SizesMatch {
    static constexpr bool value = sizes_match<H1, H2>() && !detail::holder_no_fuse<H2>::value;
};

// Builder that holds the operation and allows setting block
template<typename F, uint32_t BlockSize = 1, uint32_t MinBlock = 0, uint32_t MaxBlock = 0>
struct op_builder {
    F func;

    __host__ __device__ op_builder(F f) : func(f) {}

    template<uint32_t NewBlockSize>
    __host__ __device__ auto block() const {
        return op_builder<F, NewBlockSize, 0, 0>(func);
    }

    /// Mark this operation as tunable with a block size range [Min, Max].
    /// The default block size is Min. The autotune system will explore
    /// powers of 2 within [Min, Max].
    template<uint32_t Min, uint32_t Max>
    __host__ __device__ auto block_range() const {
        static_assert(Min > 0 && Max >= Min, "block_range requires 0 < Min <= Max");
        static_assert((Max & (Max - 1)) == 0, "block_range Max must be a power of 2");
        return op_builder<F, Min, Min, Max>(func);
    }

    static constexpr uint32_t min_block = MinBlock;
    static constexpr uint32_t max_block = MaxBlock;
    static constexpr bool is_tunable = (MinBlock > 0 && MaxBlock > 0);
};

// Helper to create builder
template<typename F>
__host__ __device__ auto op(F func) {
    return op_builder<F>(func);
}

/// Tag payload of a SORT holder (the operator has no user functor).
struct sort_spec {};

/// Payload of a SORT_CMP holder: the user's comparator.
template<typename Cmp>
struct sort_cmp_spec {
    Cmp cmp;
};

namespace detail {
/// .top_k(k): the filter after the sort that keeps sorted positions [0, k).
struct top_k_keep {
    uint64_t k;
    template<typename Ctx, typename... Rest>
    __device__ bool operator()(Ctx&, uint64_t pos, Rest...) const { return pos < k; }
};
/// .top_k(k): drops the sorted position; the stages after see the items as they were
/// (ctx.get_task_id() there is still the rank).
struct top_k_items {
    template<typename Ctx, typename... Rest>
    __device__ auto operator()(Ctx&, uint64_t, Rest... r) const -> CudaTuple<Rest...> { return CudaTuple<Rest...>(r...); }
};

__host__ __device__ constexpr bool is_group_primitive_op(operator_type op) {
    return op == operator_type::SCAN || op == operator_type::SORT || op == operator_type::SORT_CMP ||
           op == operator_type::REDUCE_BY_KEY;
}
/// A whole-group primitive whose group is still open: only transforms / filters after it.
template<typename... Hs>
__host__ __device__ constexpr bool has_open_group_primitive() {
    if constexpr (sizeof...(Hs) == 0) {
        return false;
    } else {
        constexpr operator_type ops[] = {Hs::operation...};
        bool open = false;
        for (operator_type op : ops) {
            if (is_group_primitive_op(op)) open = true;
            else if (op != operator_type::TRANSFORM && op != operator_type::FILTER) open = false;
        }
        return open;
    }
}
}  // namespace detail

// Lambda holder that defers function pointer creation until argument types are known
// Lambda holder that stores lambda instance for device compatibility
//
// `TiedToPrev` is a JIT-autotune annotation: when true, the autotuner picks
// this holder's block_size to match the most recent preceding tunable holder
// (its "lead"). Used via `.tune_fusion()` on the flow to keep adjacent fusable
// ops sharing a block size — preserving fusion across the sweep.

template<typename LambdaType, const operator_type op, const bool can_fuse, size_t MetadataSlot = (size_t)-1, uint32_t BlockSize = 1, uint32_t MinBlock = 0, uint32_t MaxBlock = 0, bool TiedToPrev = false, uint32_t Saturate = 0, uint32_t MinSaturate = 0, uint32_t MaxSaturate = 0>
struct lambda_holder {
    static constexpr operator_type operation = op;
    /// Marked .no_fuse(): runs as its own task. It stays `fusable` (a transform /
    /// filter group like any other); can_fuse() refuses to join it with a neighbour
    /// and SizesMatch refuses to take it as a group's terminator. (Making it
    /// non-fusable sent a transform down paths meant for reduce / for_each-style
    /// operators and gave intermittently wrong results.)
    static constexpr bool no_fuse = detail::is_no_fuse_fn<LambdaType>::value;
    static constexpr bool fusable = can_fuse && (ANDES_FUSION != 0);
    static constexpr size_t metadata_slot = MetadataSlot;
    static constexpr uint32_t block_size = BlockSize;
    using context_tag = task_path_context_tag;
    static constexpr uint32_t min_block = MinBlock;
    static constexpr uint32_t max_block = MaxBlock;
    static constexpr bool is_tunable = (MinBlock > 0 && MaxBlock > 0);
    static constexpr bool is_tied    = TiedToPrev;
    // Recurse coarsening SATURATION width (Lever B) — a threshold on the live
    // recurse frontier (# concurrent recursive tasks this round), NOT depth or
    // size. saturate==0 disables coarsening. Fully automatic: once the frontier
    // is wide enough to saturate the GPU (>= saturate), ctx.subtask folds a
    // child's subtree inline instead of spawning. Because the threshold tracks
    // machine width rather than problem size, ONE tuned value transfers across
    // all input sizes. [min,max]_saturate mark the autotuner sweep range.
    static constexpr uint32_t saturate = Saturate;
    static constexpr uint32_t min_saturate = MinSaturate;
    static constexpr uint32_t max_saturate = MaxSaturate;
    static constexpr bool saturate_tunable = (MinSaturate > 0 && MaxSaturate > 0);
    
    using lambda_type = LambdaType;  // Expose lambda type for type checking

    LambdaType lambda;  // Store the lambda instance

    // ── Monadic-lift dispatch (Phase 1: TRANSFORM only) ────────────────────
    // When the chain delivers a single monadic arg (e.g. `Maybe<int>`) to a
    // TRANSFORM step, the user's lambda is written against the unwrapped
    // value type. The holder unwraps, calls the user lambda, and re-wraps
    // each scalar of the auto-wrapped result in the monad. Empty inputs
    // short-circuit to an all-empty CudaTuple without invoking the lambda.
    //
    // `lift_dispatch_v<Ctx, Args...>` is `true` iff this step should take the
    // monadic path. All other holders, operators, and Args... shapes fall
    // through to the existing non-monadic behavior bit-for-bit.
    template<typename... Args>
    static constexpr bool lift_dispatch_v =
        op == operator_type::TRANSFORM
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // FILTER monadic dispatch: present-and-pred-true passes; empty or
    // pred-false fails. Requires the monad to be MonadPlus (i.e. have a
    // notion of empty) — fires a clean compile error on Expected and
    // similar.
    template<typename... Args>
    static constexpr bool lift_filter_dispatch_v =
        op == operator_type::FILTER
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>)
        && (... && ::andes::is_monad_plus_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // REDUCE monadic dispatch: present values are unwrapped and accumulated;
    // empty values skip the contribution (skip-empty semantics — matches the
    // ergonomics of .unwrap_present().reduce() but without the explicit step).
    // Result type stays as the user's reducer's get_result() — no Maybe wrap.
    template<typename... Args>
    static constexpr bool lift_reduce_dispatch_v =
        op == operator_type::REDUCE
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // AGGREGATE monadic dispatch: present values are unwrapped, lambda
    // computes the to-be-collected value, vec->push_back happens. Empty
    // values skip the push (but still participate in try_finalize so the
    // framework's task-completion counting stays correct).
    template<typename... Args>
    static constexpr bool lift_aggregate_dispatch_v =
        op == operator_type::AGGREGATE
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // AGGREGATE_BY_KEY monadic dispatch — same shape as AGGREGATE but the
    // lambda's return is a CudaTuple<Key, Value> destined for a hash table.
    template<typename... Args>
    static constexpr bool lift_aggregate_by_key_dispatch_v =
        op == operator_type::AGGREGATE_BY_KEY
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // RECURSE monadic dispatch. Empty inputs are short-circuited by the
    // RECURSE branch in task.cuh::execute_chain (no user lambda call, no
    // recursive subtask). For present inputs, the lambda receives the
    // unwrapped value; the lambda's return type is opaque (the user's
    // choice) so we don't auto-wrap or lift it.
    template<typename... Args>
    static constexpr bool lift_recurse_dispatch_v =
        op == operator_type::RECURSE
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // CARRY monadic dispatch. Empty short-circuits the entire downstream
    // chain (no carry stored, no continuation). Present unwraps to T,
    // user lambda returns CudaTuple<carried, passthrough> on the raw
    // value; carry is stashed and the passthrough continues downstream
    // as concrete types (no re-wrapping).
    template<typename... Args>
    static constexpr bool lift_carry_dispatch_v =
        op == operator_type::CARRY
        && sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // Helper to check if lambda is callable with context (SFINAE-friendly)
    template<typename Ctx, typename... Args>
    struct is_callable_with_context_impl {
    private:
        template<typename L, typename C, typename... A>
        static auto test(int) -> decltype(std::declval<L>()(std::declval<C&>(), std::declval<A>()...), std::true_type{});

        template<typename, typename, typename...>
        static std::false_type test(...);

    public:
        static constexpr bool value = decltype(test<LambdaType, Ctx, Args...>(0))::value;
    };

    // Lifted variant: check callability against the unwrapped value type.
    // Variadic primary acts as the type-substitution fallback when Args
    // doesn't have arity 1 — keeps the name resolvable so lazy_callable_select
    // can short-circuit before instantiation. The single-arg specialization
    // is the real implementation; it's only instantiated when ::value is
    // accessed, which lazy_callable_select skips on the non-monadic path.
    template<typename Ctx, typename... Args>
    struct is_callable_with_context_lifted_impl {
        static constexpr bool value = false;
    };

    template<typename Ctx, typename M>
    struct is_callable_with_context_lifted_impl<Ctx, M> {
        static constexpr bool value = is_callable_with_context_impl<Ctx,
            typename ::andes::monad_traits<std::remove_cv_t<std::remove_reference_t<M>>>::value_type>::value;
    };

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context =
        ::andes::lazy_callable_select<
            (lift_dispatch_v<Args...> || lift_filter_dispatch_v<Args...>
             || lift_reduce_dispatch_v<Args...> || lift_aggregate_dispatch_v<Args...>
             || lift_aggregate_by_key_dispatch_v<Args...>
             || lift_recurse_dispatch_v<Args...>
             || lift_carry_dispatch_v<Args...>),
            is_callable_with_context_impl<Ctx, Args...>,
            is_callable_with_context_lifted_impl<Ctx, Args...>>::value;

    // Auto-wrap helper: TRANSFORM ops promote a raw scalar return into
    // CudaTuple<T> so users can write `return x + 1;` without `wrap()`.
    // Matches the runtime auto-wrap in apply() below.
    template<typename Raw, bool IsTransform>
    struct maybe_wrap_result { using type = Raw; };
    template<typename Raw>
    struct maybe_wrap_result<Raw, true> {
        using type = std::conditional_t<is_cuda_tuple_v<Raw>, Raw, CudaTuple<Raw>>;
    };

    // Deduce the return type with a friendly diagnostic on signature
    // mismatch. `safe_invoke_result_t` fires a static_assert when the
    // lambda is not callable as (Ctx&, Args...), then yields the actual
    // decltype on success. `maybe_wrap_result` then promotes a bare
    // scalar return into CudaTuple<T> for TRANSFORM ops.
    //
    // Note: aggregate / carry / aggregate_by_key conceptually require a
    // CudaTuple return, but a static_assert here over-fires because the
    // chain trace (TraceFlowTypes / ComputeIntermediateResultImpl) drives
    // `Raw` through aggregate-specific lowering that doesn't surface the
    // original lambda return type unchanged. Leaving that diagnostic off
    // for now.
    template<typename Ctx, typename... Args>
    struct result_dispatch {
        using inner = ::andes::diagnostics::safe_invoke_result_t<LambdaType, Ctx, Args...>;
        using type = typename maybe_wrap_result<inner, op == operator_type::TRANSFORM>::type;
    };

    // Variadic primary — fallback when Args isn't arity 1. Never reached
    // because std::conditional_t gates this branch on lift_dispatch_v.
    // Kept here so the type name resolves under any Args pack.
    template<typename Ctx, typename... Args>
    struct result_dispatch_lifted {
        using type = CudaTuple<>;
    };

    template<typename Ctx, typename M>
    struct result_dispatch_lifted<Ctx, M> {
        using M_clean = std::remove_cv_t<std::remove_reference_t<M>>;
        using InnerT = typename ::andes::monad_traits<M_clean>::value_type;
        using raw_inner = ::andes::diagnostics::safe_invoke_result_t<LambdaType, Ctx, InnerT>;
        using wrapped = typename maybe_wrap_result<raw_inner, true>::type;

        // bind-vs-fmap detect: if the auto-wrapped result is CudaTuple<R0>
        // with R0 in the same monad family as M_clean, the user functor is
        // already returning M<U> — pass through (true bind, no pure-wrap).
        // Otherwise lift each tuple element via monad_traits::pure (fmap).
        template <typename W> struct is_bind : std::false_type {};
        template <typename R0>
        struct is_bind<CudaTuple<R0>> : ::andes::same_monad_family<M_clean, R0> {};

        using type = std::conditional_t<is_bind<wrapped>::value,
            wrapped,
            ::andes::lift_tuple_in_monad_t<M_clean, wrapped>>;
    };

    // Monadic-aware aggregate result type — variadic primary fallback,
    // single-arg specialization computes the lambda's return type for the
    // unwrapped value. Unlike transform's lifted path this does NOT
    // re-wrap the result in the monad: aggregate collects the raw scalar
    // (or LocalVector) into a ConcurrentVector regardless of upstream
    // monad shape; empty inputs are simply skipped from the collection.
    template<typename Ctx, typename... Args>
    struct result_dispatch_lifted_aggregate {
        using type = CudaTuple<>;  // unreachable fallback
    };

    template<typename Ctx, typename M>
    struct result_dispatch_lifted_aggregate<Ctx, M> {
        using M_clean = std::remove_cv_t<std::remove_reference_t<M>>;
        using InnerT = typename ::andes::monad_traits<M_clean>::value_type;
        using type = ::andes::diagnostics::safe_invoke_result_t<LambdaType, Ctx, InnerT>;
    };

    // Monadic-aware CARRY result type. The lambda is called on the
    // unwrapped value; its raw return (CudaTuple<carried, passthrough>)
    // is passed through unchanged — passthrough is concrete types
    // downstream (no re-wrap into the monad).
    template<typename Ctx, typename... Args>
    struct result_dispatch_lifted_carry {
        using type = CudaTuple<>;  // unreachable fallback
    };

    template<typename Ctx, typename M>
    struct result_dispatch_lifted_carry<Ctx, M> {
        using M_clean = std::remove_cv_t<std::remove_reference_t<M>>;
        using InnerT = typename ::andes::monad_traits<M_clean>::value_type;
        using type = ::andes::diagnostics::safe_invoke_result_t<LambdaType, Ctx, InnerT>;
    };

    template<typename Ctx, typename... Args>
    using result_type_with_args = typename std::conditional_t<
        lift_carry_dispatch_v<Args...>,
        result_dispatch_lifted_carry<Ctx, Args...>,
        std::conditional_t<
            lift_dispatch_v<Args...>,
            result_dispatch_lifted<Ctx, Args...>,
            std::conditional_t<
                (lift_aggregate_dispatch_v<Args...>
                 || lift_aggregate_by_key_dispatch_v<Args...>),
                result_dispatch_lifted_aggregate<Ctx, Args...>,
                result_dispatch<Ctx, Args...>
            >
        >
    >::type;

    __host__ __device__ lambda_holder(LambdaType lam) : lambda(lam) {}

    __host__ __device__ void debug_print_addresses() const {
        #ifdef __CUDA_ARCH__
        printf("Device lambda_holder: this=%p, lambda=%p, sizeof(lambda)=%lu, block_size=%u\n",
               (void*)this, (void*)&lambda, sizeof(lambda), block_size);
        #else
        printf("Host lambda_holder: this=%p, lambda=%p, sizeof(lambda)=%lu\n",
               (void*)this, (void*)&lambda, sizeof(lambda));
        #endif
    }

    // ── Lifted-apply helper: exactly one monadic arg ──────────────────────
    // Extracted as its own overload so the lifted unwrap/call/rewrap doesn't
    // share variadic-pack scaffolding with the plain path. Only instantiated
    // when `lift_dispatch_v<Args...>` is true, so the wrap_tuple_in_monad /
    // monad_traits references stay dead-code on every non-monadic chain.
    //
    // bind-vs-fmap dispatch matches result_dispatch_lifted: if the user
    // functor's auto-wrapped return is CudaTuple<R0> with R0 in the same
    // monad family, treat the call as `bind` (pass through without
    // pure-wrapping — avoids producing M<M<U>>). Otherwise treat as `fmap`
    // and lift each element of the auto-wrapped tuple.
    template<typename ContextType, typename M_>
    __host__ __device__ auto apply_lifted(ContextType& ctx, M_ const& m) const {
        using M_clean = std::remove_cv_t<std::remove_reference_t<M_>>;
        using ResultT = result_type_with_args<ContextType, M_>;
        if (m.has_value()) {
            auto raw = lambda(ctx, *m);
            // Auto-wrap scalar -> CudaTuple<scalar> (mirrors trace and
            // non-monadic path), then check bind vs fmap on the wrapped tuple.
            if constexpr (is_cuda_tuple_v<decltype(raw)>) {
                using raw_t = decltype(raw);
                if constexpr (result_dispatch_lifted<ContextType, M_>::template is_bind<raw_t>::value) {
                    return raw;  // bind: user already produced M<U>
                } else {
                    return ::andes::detail::wrap_tuple_in_monad<M_clean>(raw);
                }
            } else {
                auto wrapped_val = wrap(raw);
                using wrapped_t = decltype(wrapped_val);
                if constexpr (result_dispatch_lifted<ContextType, M_>::template is_bind<wrapped_t>::value) {
                    return wrapped_val;
                } else {
                    return ::andes::detail::wrap_tuple_in_monad<M_clean>(wrapped_val);
                }
            }
        } else {
            return ResultT{};  // CudaTuple<Maybe<U>, ...> default-init = all empty.
        }
    }

    // ── Filter-lifted: pred(*m) on present, false on empty ───────────────
    // Used by op == FILTER with a single monadic arg. The user's pred takes
    // the unwrapped value type; empty inputs are treated as "fail" so the
    // chain's filter machinery drops them.
    template<typename ContextType, typename M_>
    __host__ __device__ bool apply_filter_lifted(ContextType& ctx, M_ const& m) const {
        if (!m.has_value()) return false;
        return static_cast<bool>(lambda(ctx, *m));
    }

    // ── Recurse-lifted: unwrap *m and call lambda ─────────────────────────
    // The empty case is short-circuited by the RECURSE branch in
    // task.cuh::execute_chain before apply_holder is invoked, so this is
    // always called with a present Maybe. Return type is whatever the
    // user's lambda yields — no auto-wrap, no lift.
    template<typename ContextType, typename M_>
    __host__ __device__ auto apply_recurse_lifted(ContextType& ctx, M_ const& m) const {
        return lambda(ctx, *m);
    }

    // Apply using stored lambda instance
    template<typename ContextType, typename... Args>
    __host__ __device__ auto apply(ContextType& ctx, Args&&... args) const {
        if constexpr (lift_dispatch_v<Args...>) {
            return apply_lifted(ctx, std::forward<Args>(args)...);
        } else if constexpr (lift_filter_dispatch_v<Args...>) {
            return apply_filter_lifted(ctx, std::forward<Args>(args)...);
        } else if constexpr (lift_recurse_dispatch_v<Args...>) {
            return apply_recurse_lifted(ctx, std::forward<Args>(args)...);
        } else {
            auto result = lambda(ctx, std::forward<Args>(args)...);

            // Auto-wrap for TRANSFORM operations if result is not already a CudaTuple
            if constexpr (op == operator_type::TRANSFORM) {
                if constexpr (is_cuda_tuple_v<decltype(result)>) {
                    return result;
                } else {
                    return wrap(result);
                }
            } else {
                return result;
            }
        }
    }

    // operator() delegate. Lets `args.apply_with_context(holder, ctx)` route
    // through `apply()` (and thus through the monadic-lift dispatch) instead
    // of calling `holder.lambda` directly, which would bypass the lift.
    // task.cuh::apply_holder uses this for the monadic TRANSFORM path.
    template<typename ContextType, typename... Args>
    __host__ __device__ auto operator()(ContextType& ctx, Args&&... args) const {
        return apply(ctx, std::forward<Args>(args)...);
    }
    
    // Apply without context (backward compatibility)
    template<typename... Args>
    __host__ __device__ auto apply(Args&&... args) const {
        auto result = lambda(std::forward<Args>(args)...);
        
        // Auto-wrap for TRANSFORM operations if result is not already a CudaTuple
        if constexpr (op == operator_type::TRANSFORM) {
            if constexpr (is_cuda_tuple_v<decltype(result)>) {
                return result;
            } else {
                return wrap(result);
            }
        } else {
            return result;
        }
    }
};

// Holder for `.unwrap_present()` — monadic exit operator.
//
// Conceptually a fused filter+extract: drops every empty `Maybe<T>` element
// and hands the unwrapped `T` to the next chain step. Has no user lambda;
// the behavior is fixed by the operator's semantics.
//
// Type semantics:
//   - Accepts exactly one arg, and that arg must satisfy `is_monadic_v` and
//     `is_monad_plus_v` (we need a notion of "empty" to filter on).
//   - Output type is the monad's `value_type`, threaded into downstream
//     holders. So `Flow<Maybe<int>>::unwrap_present()` becomes `Flow<int>`.
//
// Fusion: fusable. The evaluator inlines the has_value() check inline with
// the surrounding fused kernel, so empty inputs cost a branch and nothing
// more.
struct unwrap_present_holder {
    static constexpr operator_type operation = operator_type::UNWRAP_PRESENT;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    using context_tag = task_path_context_tag;
    static constexpr uint32_t min_block = 0;
    static constexpr uint32_t max_block = 0;
    static constexpr bool is_tunable = false;

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context =
        sizeof...(Args) == 1 &&
        (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // Output type: the inner value of the single monadic arg, threaded into
    // a CudaTuple<T> so it slots into the chain like a transform output.
    template<typename Ctx, typename M>
    using result_type_with_args = CudaTuple<
        typename ::andes::monad_traits<std::remove_cv_t<std::remove_reference_t<M>>>::value_type>;

    constexpr unwrap_present_holder() = default;

    __host__ __device__ unwrap_present_holder(int /*ignored*/) {}  // for parity with lambda_holder ctor

    // apply() is invoked by the evaluator's UNWRAP_PRESENT branch only on the
    // has_value() path; the empty path is handled by the evaluator directly
    // (it short-circuits to make_empty() before this is called).
    template<typename ContextType, typename M>
    __host__ __device__ auto apply(ContextType& /*ctx*/, M const& m) const {
        return wrap(*m);
    }
};

// Holder for `.unwrap_or(default)` — monadic exit operator that does NOT drop
// empties. Instead emits the stored default value for any empty Maybe. Output
// type is the monad's value_type; element count is preserved (no filtering).
//
// Fusable. Each call is `m.has_value() ? *m : default_value` — one branch,
// no queue hops.
template <typename DefaultType>
struct unwrap_or_holder {
    static constexpr operator_type operation = operator_type::UNWRAP_OR;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    using context_tag = task_path_context_tag;
    static constexpr uint32_t min_block = 0;
    static constexpr uint32_t max_block = 0;
    static constexpr bool is_tunable = false;

    DefaultType default_value;

    unwrap_or_holder() = default;
    __host__ __device__ unwrap_or_holder(DefaultType d) : default_value(d) {}

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context =
        sizeof...(Args) == 1 &&
        (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // Output type: the monad's inner value_type, threaded into a CudaTuple
    // so the chain re-flattens it for the next holder.
    template<typename Ctx, typename M>
    using result_type_with_args = CudaTuple<
        typename ::andes::monad_traits<std::remove_cv_t<std::remove_reference_t<M>>>::value_type>;

    template<typename ContextType, typename M>
    __host__ __device__ auto apply(ContextType& /*ctx*/, M const& m) const {
        using InnerT = typename ::andes::monad_traits<
            std::remove_cv_t<std::remove_reference_t<M>>>::value_type;
        return wrap(m.has_value() ? *m : static_cast<InnerT>(default_value));
    }

    // operator() delegate so args.apply_with_context(holder, ctx) — the
    // default lambda-less route in apply_holder — finds it.
    template<typename ContextType, typename M>
    __host__ __device__ auto operator()(ContextType& ctx, M const& m) const {
        return apply(ctx, m);
    }
};

// Holder for `.wrap_in<M>()` — monadic entry operator that lifts each plain
// T into M<T> via `monad_traits<M<T>>::pure(x)`. The template-template
// parameter constrains it to monads of shape `M<T>` (single value type);
// multi-parameter monads (Expected, State) need their own entry helpers.
template <template <typename> class MTmpl>
struct wrap_in_holder {
    static constexpr operator_type operation = operator_type::WRAP_IN;
    static constexpr bool fusable = (ANDES_FUSION != 0);
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    using context_tag = task_path_context_tag;
    static constexpr uint32_t min_block = 0;
    static constexpr uint32_t max_block = 0;
    static constexpr bool is_tunable = false;

    constexpr wrap_in_holder() = default;
    __host__ __device__ wrap_in_holder(int /*ignored*/) {}

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = sizeof...(Args) == 1;

    template<typename Ctx, typename T>
    using result_type_with_args = CudaTuple<MTmpl<T>>;

    template<typename ContextType, typename T>
    __host__ __device__ auto apply(ContextType& /*ctx*/, T x) const {
        return wrap(::andes::monad_traits<MTmpl<T>>::pure(x));
    }

    template<typename ContextType, typename T>
    __host__ __device__ auto operator()(ContextType& ctx, T x) const {
        return apply(ctx, x);
    }
};

// Holder for for_each — the lambda's operator()(ctx, args...) returns DIMS<N>(...).
// Lambdas are supported natively; no get_dims() member is required on the functor.
//
// may_smem_alloc: opt-out tag for the inline Group 0 optimization.  When
// false (the default) the inline path in TaskPath::first_group_inline_safe
// assumes the user's for_each lambda does not call ctx.allocate() and uses
// a small (16 B header-only) __shared__ smem buffer.  Users whose for_each
// lambda needs to allocate from ctx.allocate() must opt out via
// for_each_builder::may_smem_alloc(); the trait then forces the executor
// path so the lambda gets the full executor-sized smem region.
template<typename LambdaType, size_t MetadataSlot = (size_t)-1, uint32_t BlockSize = 1, bool MayBeEmpty = false, bool MaySmemAlloc = false>
struct for_each_holder {
    static constexpr operator_type operation = operator_type::FOR_EACH;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = MetadataSlot;
    static constexpr uint32_t block_size = BlockSize;
    using context_tag = task_path_context_tag;
    static constexpr bool may_be_empty = MayBeEmpty;
    static constexpr bool may_smem_alloc = MaySmemAlloc;

    LambdaType lambda;

    __host__ __device__ for_each_holder(LambdaType lam) : lambda(lam) {}

    // ── Monadic dispatch (single MonadPlus arg) ───────────────────────────
    // User lambda takes the unwrapped value type and returns DIMS<N>. Empty
    // input spawns zero children — uses the DIMS default-init, which yields
    // a zero-sized DIMS so the host-side for_each branch's get_size() == 0
    // check kicks in. Requires MonadPlus so "empty" is well-defined.
    template<typename... Args>
    static constexpr bool lift_for_each_dispatch_v =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>)
        && (... && ::andes::is_monad_plus_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    template<typename Ctx, typename... Args>
    struct is_callable_impl {
    private:
        template<typename L, typename C, typename... A>
        static auto test(int) -> decltype(std::declval<L>()(std::declval<C&>(), std::declval<A>()...), std::true_type{});
        template<typename, typename, typename...>
        static std::false_type test(...);
    public:
        static constexpr bool value = decltype(test<LambdaType, Ctx, Args...>(0))::value;
    };

    // Variadic primary + single-arg specialization, same pattern as the
    // lambda_holder version. The primary keeps the type name resolvable for
    // non-single-arg Args so lazy_callable_select can short-circuit before
    // instantiation.
    template<typename Ctx, typename... Args>
    struct is_callable_lifted_impl {
        static constexpr bool value = false;
    };

    template<typename Ctx, typename M>
    struct is_callable_lifted_impl<Ctx, M> {
        static constexpr bool value = is_callable_impl<Ctx,
            typename ::andes::monad_traits<std::remove_cv_t<std::remove_reference_t<M>>>::value_type>::value;
    };

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context =
        ::andes::lazy_callable_select<
            lift_for_each_dispatch_v<Args...>,
            is_callable_impl<Ctx, Args...>,
            is_callable_lifted_impl<Ctx, Args...>>::value;

    template<typename DimsT, size_t... Is>
    __host__ __device__ static DimsT make_zero_dims_impl(std::index_sequence<Is...>) {
        return DimsT(((void)Is, uint64_t{0})...);
    }

    template<typename DimsT, uint32_t N>
    __host__ __device__ static DimsT make_zero_dims_arity(std::integral_constant<uint32_t, N>) {
        return make_zero_dims_impl<DimsT>(std::make_index_sequence<N>{});
    }

    template<typename ContextType, typename M_>
    __host__ __device__ auto apply_lifted(ContextType& ctx, M_ const& m) const {
        using DimsT = decltype(lambda(ctx, *m));
        if (m.has_value()) {
            return lambda(ctx, *m);
        } else {
            // DIMS<N> has no default ctor; build an N-zero instance from the
            // arity baked into DimsT. The user's for_each handler interprets
            // zero-sized dims as "no children to spawn", same as the
            // non-monadic .may_be_empty() path.
            return make_zero_dims_arity<DimsT>(
                std::integral_constant<uint32_t,
                    sizeof(decltype(std::declval<DimsT>().dimensions)) / sizeof(uint64_t)>{});
        }
    }

    template<typename ContextType, typename... Args>
    __host__ __device__ auto apply(ContextType& ctx, Args&&... args) const {
        if constexpr (lift_for_each_dispatch_v<Args...>) {
            return apply_lifted(ctx, std::forward<Args>(args)...);
        } else {
            return lambda(ctx, std::forward<Args>(args)...);
        }
    }

    // operator() delegate so the apply_holder default path routes the lifted
    // case through apply().
    template<typename ContextType, typename... Args>
    __host__ __device__ auto operator()(ContextType& ctx, Args&&... args) const {
        return apply(ctx, std::forward<Args>(args)...);
    }
};

// Builder for for_each that allows setting may_be_empty and may_smem_alloc
template<typename F, bool MayBeEmpty = false, bool MaySmemAlloc = false>
struct for_each_builder {
    F func;

    __host__ __device__ for_each_builder(F f) : func(f) {}

    __host__ __device__ auto may_be_empty() const {
        return for_each_builder<F, true, MaySmemAlloc>(func);
    }

    // Opt out of the inline Group 0 optimization for a for_each whose lambda
    // calls ctx.allocate().  See for_each_holder's may_smem_alloc note.
    __host__ __device__ auto may_smem_alloc() const {
        return for_each_builder<F, MayBeEmpty, true>(func);
    }
};

// Passthrough transform for subflow continuation
struct PassthroughTransform {
    template<typename Context, typename... Args>
    __device__ CudaTuple<Args...> operator()(Context& ctx, Args... args) const {
        return wrap(args...);
    }
};

// Holder for subflow - executes a subflow asynchronously
template<typename SubFlowType>
struct subflow_holder {
    static constexpr operator_type operation = operator_type::SUBFLOW;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    
    using SubFlowType_t = SubFlowType;  // Expose for type computation
    
    SubFlowType subflow;
    
    __host__ __device__ subflow_holder(SubFlowType f) : subflow(f) {}
};

// Holder for device execution - stores TaskPath pointer
template<typename TaskPathType>
struct subflow_holder_with_taskpath {
    static constexpr operator_type operation = operator_type::SUBFLOW;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    
    using TaskPathType_t = TaskPathType;
    // Extract SubFlowType from TaskPath<FlowType, ExecutorType>
    using SubFlowType_t = typename TaskPathType::flow_type;
    
    TaskPathType* device_taskpath;
    
    __host__ __device__ subflow_holder_with_taskpath(TaskPathType* tp) : device_taskpath(tp) {}
};

// Holder for device_subflow - user functor runs on device and returns DeviceFuture*
// The functor must have an explicit return type (e.g. -> DeviceFuture<int>*),
// not auto, so the type system can deduce result types without parsing the body.
template<typename LambdaType>
struct device_subflow_holder {
    static constexpr operator_type operation = operator_type::DEVICE_SUBFLOW;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    using context_tag = task_path_context_tag;

    using lambda_type = LambdaType;

    LambdaType lambda;

    __host__ __device__ device_subflow_holder(LambdaType f) : lambda(f) {}

    template<typename Ctx, typename... Args>
    static constexpr bool is_callable_with_context = true;

    // Monadic dispatch flag — same shape as the other operators: a
    // single Maybe-arg input means the user lambda is written against
    // the unwrapped value type. Empty short-circuits the whole step
    // (no future allocated). Present unwraps T and the lambda still
    // returns DeviceFuture<U>* — the inner future type drives the
    // downstream chain.
    template<typename... Args>
    static constexpr bool lift_device_subflow_dispatch_v =
        sizeof...(Args) == 1
        && (... && ::andes::is_monadic_v<std::remove_cv_t<std::remove_reference_t<Args>>>);

    // Variadic primary fallback — never reached because the
    // std::conditional_t below gates on lift_device_subflow_dispatch_v.
    template<typename Ctx, typename... Args>
    struct result_dispatch_plain {
        using type = decltype(std::declval<LambdaType>()(std::declval<Ctx&>(), std::declval<Args>()...));
    };

    template<typename Ctx, typename... Args>
    struct result_dispatch_lifted_devsub {
        using type = void;  // unreachable fallback
    };

    template<typename Ctx, typename M>
    struct result_dispatch_lifted_devsub<Ctx, M> {
        using M_clean = std::remove_cv_t<std::remove_reference_t<M>>;
        using InnerT = typename ::andes::monad_traits<M_clean>::value_type;
        using type = decltype(std::declval<LambdaType>()(std::declval<Ctx&>(), std::declval<InnerT>()));
    };

    template<typename Ctx, typename... Args>
    using result_type_with_args = typename std::conditional_t<
        lift_device_subflow_dispatch_v<Args...>,
        result_dispatch_lifted_devsub<Ctx, Args...>,
        result_dispatch_plain<Ctx, Args...>
    >::type;
    
    // Validate return type at instantiation — catches 'auto' returns
    template<typename Ctx, typename... Args>
    static constexpr void check_return_type() {
        using R = result_type_with_args<Ctx, Args...>;
        static_assert(!std::is_void_v<R>,
            "\n\n"
            "================================================================================\n"
            "ERROR: device_subflow functor must not use 'auto' as its return type.\n"
            "--------------------------------------------------------------------------------\n"
            "The return type must be explicitly specified so the flow system can deduce\n"
            "downstream types at compile time without parsing the function body.\n"
            "\n"
            "CORRECT:\n"
            "  struct MyFunctor {\n"
            "    template<typename Ctx>\n"
            "    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {\n"
            "      ...\n"
            "      return future;\n"
            "    }\n"
            "  };\n"
            "\n"
            "WRONG:\n"
            "  __device__ auto operator()(Ctx& ctx, int x) const { ... }\n"
            "================================================================================\n"
        );
    }
    
    template<typename ContextType, typename... Args>
    __host__ __device__ auto apply(ContextType& ctx, Args&&... args) const {
        return lambda(ctx, std::forward<Args>(args)...);
    }
};

// Holder for while loop condition check
template<typename ConditionFunctor>
struct while_condition_holder {
    static constexpr operator_type operation = operator_type::WHILE_CONDITION;
    static constexpr bool fusable = false;  // Must be its own task
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    using context_tag = task_path_context_tag;
    
    ConditionFunctor condition;
    
    __host__ __device__ while_condition_holder(ConditionFunctor c) : condition(c) {}
};

// Holder for while loop body (subflow)
template<typename SubFlowType>
struct while_body_holder {
    static constexpr operator_type operation = operator_type::WHILE_BODY;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    
    using SubFlowType_t = SubFlowType;
    
    SubFlowType subflow;
    
    __host__ __device__ while_body_holder(SubFlowType f) : subflow(f) {}
};

// Device-side holder for while body
template<typename TaskPathType>
struct while_body_holder_with_taskpath {
    static constexpr operator_type operation = operator_type::WHILE_BODY;
    static constexpr bool fusable = false;
    static constexpr size_t metadata_slot = (size_t)-1;
    static constexpr uint32_t block_size = 1;
    
    using TaskPathType_t = TaskPathType;
    using SubFlowType_t = typename TaskPathType::flow_type;
    
    TaskPathType* device_taskpath;
    
    __host__ __device__ while_body_holder_with_taskpath(TaskPathType* tp) : device_taskpath(tp) {}
};

// Helper to slice a tuple from Start to End (exclusive)
template<size_t Start, size_t End, typename... Ts, size_t... Is>
__host__ __device__ auto tuple_slice_impl(const CudaTuple<Ts...>& t, std::index_sequence<Is...>) {
    return ::andes::make_tuple(t.template get<Start + Is>()...);
}

template<size_t Start, size_t End, typename... Ts>
__host__ __device__ auto tuple_slice(const CudaTuple<Ts...>& t) {
    return tuple_slice_impl<Start, End>(t, std::make_index_sequence<End - Start>{});
}


/**
 * @brief Main flow builder class for GPU-accelerated functional programming
 * 
 * The flow class enables building chains of operations that execute on the GPU
 * with automatic task fusion, type safety, and asynchronous execution.
 * 
 * @tparam ExecutorType Type of the task executor
 * @tparam Holders Operation holder types in the flow chain
 * 
 * @section flow_usage Basic Usage
 * 
 * ```cpp
 * // Create executor
 * TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
 * 
 * // Define operations
 * struct AddOne {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
 *         return wrap(x + 1);
 *     }
 * };
 * 
 * struct IsEven {
 *     template<typename Context>
 *     __device__ bool operator()(Context& ctx, int x) const {
 *         return x % 2 == 0;
 *     }
 * };
 * 
 * struct MultiplyTwo {
 *     template<typename Context>
 *     __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
 *         return wrap(x * 2);
 *     }
 * };
 * 
 * // Build flow
 * auto my_flow = flow(executor)
 *     .transform(AddOne{})
 *     .filter(IsEven{})
 *     .transform(MultiplyTwo{});
 * 
 * // Execute
 * auto finalized = my_flow.finalize_with_result();
 * auto handle = finalized.submit(42);
 * executor->launch_tasks();
 * 
 * // Get result directly
 * int result = handle.get();  // Returns int directly
 * ```
 * 
 * @section flow_features Key Features
 * 
 * - **Automatic Fusion**: Adjacent fusable operations combined into single kernels
 * - **Type Safety**: Compile-time type checking of operation chains
 * - **Zero Overhead**: All flow building happens at compile time
 * - **Parallel Execution**: Configurable block and tile sizes
 * - **Asynchronous**: Non-blocking execution with futures
 * 
 * @see transform(), filter(), reduce(), for_each(), aggregate(), subflow(), while_loop()
 */
// Terminal modifier returned by flow::smem<N>(). It captures the built flow and
// forwards .finalize()/.finalize_with_result() with the per-flow declared
// dynamic-smem size N baked in (N==flow_smem_unset means "use the executor
// default"). Called after all operators, right before finalize:
//     flow(exec).transform(f).close<256>().smem<0>().finalize_with_result();
// N==0 launches the close/transform/filter typed kernel with ZERO dynamic smem,
// recovering full CDP2 occupancy for flows that never call ctx.allocate() (see
// holder_chain.cuh::flow_smem_unset). If such a flow DOES allocate, its
// allocator has capacity 0 and ctx.allocate() traps loudly rather than
// corrupting the zero-size region.
template<typename FlowT, uint32_t N>
struct FlowSmemModifier {
    FlowT flow_;
    __host__ __device__ explicit FlowSmemModifier(FlowT f) : flow_(f) {}
    auto finalize()             { return flow_.template finalize<N>(); }
    auto finalize_with_result() { return flow_.template finalize_with_result<N>(); }
};

template<typename ExecutorType, typename... Holders>
class flow {
    CudaTuple<Holders...> holders;
    ExecutorType* executor;  // Store typed executor pointer

    // Trait for the .subflow() / .while_loop() catch-all overloads: detects
    // whether a type is some `flow<E, Hs...>` instantiation. Used only to
    // route bad inputs (e.g. a raw lambda) into a friendly static_assert
    // instead of an opaque overload-resolution failure.
    template<typename> struct is_a_flow_t : std::false_type {};
    template<typename E, typename... Hs> struct is_a_flow_t<flow<E, Hs...>> : std::true_type {};
    template<typename T> static constexpr bool is_a_flow_v =
        is_a_flow_t<std::remove_cv_t<std::remove_reference_t<T>>>::value;

public:
    // Expose types for type computation
    using executor_type = ExecutorType;
    using holder_tuple_type = CudaTuple<Holders...>;
    using holder_chain_type = typename ConvertTupleToHolderChain<holder_tuple_type>::type;
    
    // Accessor for executor
    __host__ __device__ ExecutorType* get_executor() const { return executor; }

    /// True while a .scan() / .sort() / .top_k() / .sort_comparator() / .reduce_by_key()
    /// group is open (only transforms / filters after it so far). Any other op then
    /// first closes the group: finalize just appends .close(); every other op splits
    /// the group with split_group() so it still runs once per output element.
    static constexpr bool open_group = detail::has_open_group_primitive<Holders...>();

    /// Close the open group and fan out again over its output elements: the stages
    /// after it see the same (element...) stream, in output order (see group_stash.cuh).
    __host__ __device__ auto split_group() {
        return this->transform(detail::stash_put{})
            .close()
            .for_each(detail::stash_spawn{})
            .filter(detail::stash_live{})
            .transform(detail::stash_get{});
    }
    
    // Executor is required
    __host__ __device__ explicit flow(ExecutorType* exec) : executor(exec) {}

    // From an andes::runtime (anything exposing executor_type + executor()):
    // flow(rt) == flow(rt.executor()).
    // Constrained so it never competes with the copy constructor for a
    // non-const flow lvalue (flow has executor_type too, but no executor()).
    template<typename R>
        requires (!is_a_flow_v<R>) && requires(R& r) { { r.executor() } -> std::same_as<ExecutorType*>; }
    __host__ explicit flow(R& rt) : executor(rt.executor()) {}
    
    // Internal constructor for chaining (preserves executor)
    template<typename... H>
    __host__ __device__ flow(ExecutorType* exec, H... h) : holders(h...), executor(exec) {}
    
    // Transform with op_builder
    template<typename F, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock>
    __host__ __device__ auto transform(op_builder<F, BlockSize, MinBlock, MaxBlock> builder) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "transform");
        static_assert(BlockSize <= ExecutorType::ExecutorBlockSize,
            "block size exceeds ExecutorBlockSize — reduce the block size or increase the executor's block size");
        static_assert(MaxBlock == 0 || MaxBlock <= ExecutorType::ExecutorBlockSize,
            "block_range max exceeds ExecutorBlockSize — reduce the max or increase the executor's block size");
        if constexpr (MinBlock > 0 && MaxBlock > 0) {
            constexpr uint32_t resolved = BlockSize;
            auto holder = lambda_holder<F, operator_type::TRANSFORM, true, (size_t)-1, resolved, MinBlock, MaxBlock>(builder.func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            auto holder = lambda_holder<F, operator_type::TRANSFORM, true, (size_t)-1, BlockSize, MinBlock, MaxBlock>(builder.func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }
    
    /**
     * @brief Add a transformation operation to the flow
     * 
     * Applies a function to transform each input value. The function receives
     * a context reference and the input value(s), and returns the transformed result.
     * 
     * @tparam F Functor type with operator()(Context&, Args...) defined
     * @param func Transformation functor (must be stateless)
     * @return New flow with transformation appended
     * 
     * @note Fusable with adjacent transform/filter operations
     * @note Automatically unwraps CudaTuple arguments
     * 
     * **Examples**:
     * ```cpp
     * // Simple transformation
     * .transform([](auto& ctx, int x) { return x + 1; })
     * 
     * // Multi-value output
     * .transform([](auto& ctx, int x) { return wrap(x * 2, x + 1); })
     * 
     * // Using context
     * .transform([](auto& ctx, int x) { 
     *     return x + ctx.thread_id; 
     * })
     * ```
     */
    template<typename F>
    __host__ __device__ auto transform(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "transform");
        auto holder = lambda_holder<F, operator_type::TRANSFORM, true, (size_t)-1, 1>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Exit a monadic chain: drop empty elements, hand through the inner value.
     *
     * `Flow<Maybe<T>>::unwrap_present()` becomes `Flow<T>`. Empty `Maybe<T>`
     * elements are filtered out; present elements are unwrapped and passed
     * along. The operator requires that the incoming type is monadic with a
     * notion of "empty" (i.e. satisfies both `is_monadic_v` and
     * `is_monad_plus_v`); the check fires inside the evaluator's
     * `is_callable_with_context` SFINAE.
     *
     * Fusable: the has_value() check inlines with surrounding transform/filter
     * steps, so empty inputs cost a branch and nothing more.
     */
    __host__ __device__ auto unwrap_present() {
        auto holder = unwrap_present_holder{};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Exit a monadic chain by replacing empties with a default.
     *
     * `Flow<Maybe<T>>::unwrap_or(d)` becomes `Flow<T>` where each empty
     * `Maybe` becomes `d` and each present value is unwrapped. No filtering
     * — element count is preserved.
     */
    template<typename DefaultType>
    __host__ __device__ auto unwrap_or(DefaultType default_value) {
        auto holder = unwrap_or_holder<DefaultType>{default_value};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Enter a monadic chain by wrapping each value via M::pure().
     *
     * Usage: `.wrap_in<andes::Maybe>()`. The template-template parameter
     * names the target monad. Subsequent transform/filter steps are then
     * implicitly lifted by the lambda_holder dispatch.
     */
    template<template<typename> class MTmpl>
    __host__ __device__ auto wrap_in() {
        auto holder = wrap_in_holder<MTmpl>{};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    // Filter with op_builder
    template<typename F, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock>
    __host__ __device__ auto filter(op_builder<F, BlockSize, MinBlock, MaxBlock> builder) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "filter");
        static_assert(BlockSize <= ExecutorType::ExecutorBlockSize,
            "block size exceeds ExecutorBlockSize");
        static_assert(MaxBlock == 0 || MaxBlock <= ExecutorType::ExecutorBlockSize,
            "block_range max exceeds ExecutorBlockSize");
        if constexpr (MinBlock > 0 && MaxBlock > 0) {
            constexpr uint32_t resolved = BlockSize;
            auto holder = lambda_holder<F, operator_type::FILTER, true, (size_t)-1, resolved, MinBlock, MaxBlock>(builder.func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            auto holder = lambda_holder<F, operator_type::FILTER, true, (size_t)-1, BlockSize, MinBlock, MaxBlock>(builder.func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }
    
    /**
     * @brief Add a filter operation to the flow
     * 
     * Conditionally passes values through based on a predicate. If the predicate
     * returns true, the value continues to the next operation. If false, the
     * flow terminates for that value.
     * 
     * @tparam F Predicate functor type returning bool
     * @param func Filter predicate (must be stateless)
     * @return New flow with filter appended
     * 
     * @note Fusable with adjacent transform/filter operations
     * 
     * **Examples**:
     * ```cpp
     * // Keep only even numbers
     * .filter([](auto& ctx, int x) { return x % 2 == 0; })
     * 
     * // Range check
     * .filter([](auto& ctx, int x) { return x > 0 && x < 100; })
     * 
     * // Multiple conditions
     * .filter([](auto& ctx, int x) { return x > 0; })
     * .filter([](auto& ctx, int x) { return x < 100; })
     * ```
     */
    template<typename F>
    __host__ __device__ auto filter(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "filter");
        auto holder = lambda_holder<F, operator_type::FILTER, true, (size_t)-1, 1, 1>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }
    
    /**
     * @brief Add a parallel reduction operation to the flow
     *
     * Combines multiple values into a single result using parallel reduction.
     * The easiest way to build a reducer is `andes::make_reducer(...)` or one
     * of the convenience helpers `sum_reducer<T>()`, `max_reducer<T>()`,
     * `min_reducer<T>()` (see `andes/operations/lambda_reducer.cuh`). A
     * struct-based reducer (inheriting `ReducerBase` or matching the
     * identity/combine/commit interface) also works.
     *
     * @tparam F Reducer type
     * @param func Reducer instance
     * @return New flow with reduction appended
     *
     * @note Not fusable - creates task boundary
     * @note Result is automatically extracted after reduction completes
     *
     * **Example** (lambda — recommended):
     * ```cpp
     * #include <andes/operations/lambda_reducer.cuh>
     *
     * auto flow = flow(executor)
     *     .transform([] __device__ (auto& ctx, int x) { return wrap(x * 2); })
     *     .reduce(andes::sum_reducer<int>());
     *
     * // Or, build a custom reducer from three lambdas:
     * auto flow2 = flow(executor)
     *     .transform([] __device__ (auto& ctx, int x) { return wrap(x); })
     *     .reduce(andes::make_reducer(
     *         [] __host__ __device__ ()              { return 0; },
     *         [] __host__ __device__ (int a, int b)  { return a + b; },
     *         [] __device__         (int* p, int v)  { atomicAdd(p, v); }));
     * ```
     *
     * @see make_reducer, sum_reducer, max_reducer, min_reducer
     */
    template<typename F>
    __host__ __device__ auto reduce(F func) {
        if constexpr (open_group) { return split_group().reduce(func); } else {
        // Auto-wrap a bare reducer struct (one with static identity / combine /
        // commit methods) in ReducerWrapper<> so users don't need to type the
        // wrapper at the call site. LambdaReducer (returned by make_reducer /
        // sum_reducer / etc.) and ReducerWrapper itself both tag themselves
        // with `using andes_reducer_wrapper_tag = void` so the auto-wrap
        // doesn't double-wrap them.
        if constexpr (!is_reducer_wrapper_v<F> && reducer_has_fast_path_v<F>) {
            auto wrapped = ReducerWrapper<F>{};
            auto holder = lambda_holder<decltype(wrapped), operator_type::REDUCE, false>(wrapped);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            // Catch bad input at the call site with a clear diagnostic before
            // any downstream template machinery tries to use F as a reducer.
            static_assert(::andes::is_andes_reducer_v<F>,
                "\n\n"
                "================================================================================\n"
                "ERROR: argument to .reduce(...) is not a valid Andes reducer.\n"
                "--------------------------------------------------------------------------------\n"
                "Pass ONE of these:\n"
                "\n"
                "  (1) A canned reducer (the common case):\n"
                "        .reduce(andes::sum_reducer<int>())\n"
                "        .reduce(andes::max_reducer<uint32_t>())\n"
                "        .reduce(andes::min_reducer<uint64_t>())\n"
                "        .reduce(andes::bitwise_or_reducer<uint32_t>())\n"
                "\n"
                "  (2) Three captureless lambdas via make_reducer:\n"
                "        .reduce(andes::make_reducer(\n"
                "            [] __host__ __device__ ()       { return 0; },        // identity\n"
                "            [] __host__ __device__ (int a, int b) { return a+b; }, // combine\n"
                "            [] __device__         (int* p, int v) { atomicAdd(p,v); })) // commit\n"
                "\n"
                "  (3) A struct with the fast-path static methods, wrapped:\n"
                "        struct MyR { using value_type = int;\n"
                "          __host__ __device__ static int identity() { return 0; }\n"
                "          __device__ static int  combine(int a,int b){ return a+b; }\n"
                "          __device__ static void commit (int* p,int v){ atomicAdd(p,v); } };\n"
                "        .reduce(ReducerWrapper<MyR>{})\n"
                "\n"
                "Common mistakes:\n"
                "  - Passing a transform-style lambda `[](auto&,int x){...}` — that's not a reducer.\n"
                "  - Forgetting the `static` on identity/combine/commit.\n"
                "  - Using member fields instead of static methods.\n"
                "================================================================================\n");
            auto holder = lambda_holder<F, operator_type::REDUCE, false>(func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }
    }

    /**
     * @brief Exclusive prefix scan over the logical tasks of the enclosing for_each.
     *
     * Each task's value (the output of the ops before `.scan()`) is combined in
     * logical-task order; the ops after `.scan()` receive `(exclusive_prefix, value)`
     * (an inclusive scan is `combine(exclusive_prefix, value)`). Filtered-out tasks
     * contribute the identity and skip the downstream ops. Takes the same reducers
     * as `.reduce()` (only identity / combine are used). Runs as one single-pass
     * kernel (decoupled look-back). v1: block size 1, scan group must end in close().
     *
     * ```cpp
     * flow(ex).for_each([] __device__ (auto&, uint32_t* in, uint32_t* out, int n) { return DIMS<1>(n); })
     *   .transform([] __device__ (auto& c, uint32_t* in, uint32_t* out, int) { return in[c.get_task_id()]; })
     *   .scan(andes::sum_reducer<uint32_t>())
     *   .transform([=] __device__ (auto& c, uint32_t excl, uint32_t v) { out[c.get_task_id()] = excl; return wrap(); })
     *   .close();
     * ```
     */
    template<typename F>
    __host__ __device__ auto scan(F func) {
        if constexpr (open_group) return split_group().scan(func);
        else return scan_impl_(func);
    }
    template<typename F>
    __host__ __device__ auto scan_impl_(F func) {
        if constexpr (!is_reducer_wrapper_v<F> && reducer_has_fast_path_v<F>) {
            auto wrapped = ReducerWrapper<F>{};
            auto holder = lambda_holder<decltype(wrapped), operator_type::SCAN, true>(wrapped);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            static_assert(::andes::is_andes_reducer_v<F>,
                "argument to .scan(...) must be an Andes reducer (e.g. andes::sum_reducer<T>(), "
                "make_reducer(...), or a struct with static identity/combine/commit)");
            auto holder = lambda_holder<F, operator_type::SCAN, true>(func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }

    /**
     * @brief Reduce values by key over the logical tasks of the enclosing for_each.
     *
     * The op before `.reduce_by_key()` produces a `(key, value)` pair per task (32-bit
     * key: unsigned int, int or float, compared by bits); values with equal keys are
     * folded with the reducer (the same reducers as `.reduce()`). The ops after it run
     * once per distinct key with `(key, reduced_value)`; `ctx.get_task_id()` there is
     * a dense index in [0, #distinct keys), in unspecified order. Filtered-out tasks
     * contribute nothing. Hash aggregation with per-block shared-memory
     * pre-aggregation. v1: block size 1, the group must end in close().
     *
     * ```cpp
     * flow(ex).for_each([] __device__ (auto&, const uint32_t* k, const float* v, int n) { return DIMS<1>(n); })
     *   .transform([] __device__ (auto& c, const uint32_t* k, const float* v, int) {
     *       return wrap(k[c.get_task_id()], v[c.get_task_id()]); })
     *   .reduce_by_key(andes::sum_reducer<float>())
     *   .transform([=] __device__ (auto& c, uint32_t key, float sum) { ok[c.get_task_id()] = key; ov[c.get_task_id()] = sum; return wrap(); })
     *   .close();
     * ```
     */
    template<typename F>
    __host__ __device__ auto reduce_by_key(F func) {
        if constexpr (open_group) return split_group().reduce_by_key(func);
        else return reduce_by_key_impl_(func);
    }
    template<typename F>
    __host__ __device__ auto reduce_by_key_impl_(F func) {
        if constexpr (!is_reducer_wrapper_v<F> && reducer_has_fast_path_v<F>) {
            auto wrapped = ReducerWrapper<F>{};
            auto holder = lambda_holder<decltype(wrapped), operator_type::REDUCE_BY_KEY, true>(wrapped);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            static_assert(::andes::is_andes_reducer_v<F>,
                "argument to .reduce_by_key(...) must be an Andes reducer (e.g. andes::sum_reducer<T>(), "
                "make_reducer(...), or a struct with static identity/combine/commit)");
            auto holder = lambda_holder<F, operator_type::REDUCE_BY_KEY, true>(func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }

    /**
     * @brief Stable ascending sort of the logical tasks of the enclosing for_each by key.
     *
     * The ops before `.sort()` produce one key per task -- 32-bit (unsigned int, int,
     * float) or 64-bit (uint64_t, int64_t, double; 8 radix passes instead of 4) -- or a
     * `(key, value)` pair with a 4-byte trivially copyable value; the ops
     * after it run once per surviving key with `(sorted_position, key)` or
     * `(sorted_position, key, value)`, and `ctx.get_task_id()` there is the sorted
     * position. Equal keys keep logical-task order; filtered-out tasks are dropped. LSD radix sort (8-bit digits,
     * onesweep passes); a single kernel when the input fits one tile. v1: block size 1,
     * the sort group must end in close().
     *
     * ```cpp
     * flow(ex).for_each([] __device__ (auto&, const float* in, float* out, int n) { return DIMS<1>(n); })
     *   .transform([] __device__ (auto& c, const float* in, float* out, int) { return in[c.get_task_id()]; })
     *   .sort()
     *   .transform([=] __device__ (auto&, uint64_t pos, float k) { out[pos] = k; return wrap(); })
     *   .close();
     * ```
     */
    __host__ __device__ auto sort() {
        if constexpr (open_group) return split_group().sort();
        else return sort_impl_();
    }

    /**
     * @brief Sort by a key function: `.sort(key_fn)` is `.transform(key_fn).sort()`.
     *
     * key_fn(ctx, args...) returns a key or `wrap(key, value)` exactly as the stage
     * before a plain `.sort()` would, so it runs fused into the sort's produce pass
     * at no extra cost. Use andes::desc(k) for descending order and andes::by(a, b)
     * for a two-key (lexicographic) order:
     *
     * ```cpp
     *   .sort([] __device__ (auto&, uint32_t id, uint32_t count) { return wrap(desc(count), id); })
     *   .transform([=] __device__ (auto&, uint64_t pos, uint32_t count, uint32_t id) { ... })
     * ```
     */
    template<typename F>
    __host__ __device__ auto sort(F key_fn) {
        return this->transform(key_fn).sort();
    }

    /**
     * @brief The k first items in an order given by a comparator (k chosen at run time).
     *
     * `.top_k(k, less)`: `less(a, b)` -> bool compares two items (a strict weak order;
     * "a comes first"). The items reach the stages after it unchanged, for the k first
     * in that order, and `ctx.get_task_id()` there is the rank in [0, min(k, n)).
     * A one-value item is passed to `less` as itself; a several-value item as a
     * CudaTuple (`auto [id, count] = a;`). Ties keep logical-task order.
     *
     * ```cpp
     *   .reduce_by_key(sum_reducer<uint32_t>())                       // (id, count)
     *   .top_k(3, [] __device__ (auto a, auto b) { return a.template get<1>() > b.template get<1>(); })
     *   .transform([=] __device__ (auto& ctx, uint32_t id, uint32_t count) { top[ctx.get_task_id()] = id; return wrap(); })
     * ```
     *
     * `.top_k(k)` (no comparator) orders by a radix key like `.sort()`: the item is
     * `key` or `(key, value)`, smallest first (andes::desc(k) for largest), and is
     * handed on unchanged in the same way. Faster than a comparator when a key exists.
     */
    template<typename Cmp>
    __host__ __device__ auto top_k(uint64_t k, Cmp less) {
        return this->sort_comparator(less).filter(detail::top_k_keep{k}).transform(detail::top_k_items{});
    }
    __host__ __device__ auto top_k(uint64_t k) {
        return this->sort().filter(detail::top_k_keep{k}).transform(detail::top_k_items{});
    }

    /**
     * @brief Stable sort with a comparator: `less(a, b)` -> bool.
     *
     * For orders a radix key cannot express. The stage before it produces the
     * element (one value, or several via wrap(...)); `less` receives two elements
     * (the value itself, or a CudaTuple of the values: a.template get<0>() ...),
     * and must be a strict weak order. The stages after it run once per element
     * with (sorted_position, element values...). Equal elements keep logical-task
     * order. A merge sort (block sort + merge passes), several times slower than
     * `.sort()` / `.sort(key_fn)`: prefer a key (andes::desc / andes::by) when one exists.
     */
    template<typename Cmp>
    __host__ __device__ auto sort_comparator(Cmp less) {
        if constexpr (open_group) {
            return split_group().sort_comparator(less);
        } else {
            auto holder = lambda_holder<sort_cmp_spec<Cmp>, operator_type::SORT_CMP, true>(sort_cmp_spec<Cmp>{less});
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }

    __host__ __device__ auto sort_impl_() {
        auto holder = lambda_holder<sort_spec, operator_type::SORT, true>(sort_spec{});
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Deterministic (hyperreducer-style) reduction.
     *
     * Same reducer interface as `.reduce()` (identity / combine / commit), but
     * the result is computed by an ordered fold of per-strand views indexed by
     * `logical_tid`, so it is bitwise-stable across runs regardless of thread
     * scheduling. For *associative* combines, the result is also equal to a
     * single-threaded left-fold over the input — i.e., Cilk-style
     * serial-equivalent determinism.
     *
     * Phase 1 supports `for_each(N) -> ... -> deterministic_reduce(r)`. The
     * view array is sized to N (one slot per child) and allocated via
     * `andes::global_malloc`. The fold happens inline on the thread that
     * completes the last slot write.
     *
     * For non-associative combines (e.g. float +), the result is still
     * deterministic across runs but is a *tree fold*, not a left fold —
     * document and accept this for Phase 1.
     */
    template<typename F>
    __host__ __device__ auto deterministic_reduce(F func) {
        // Auto-wrap a bare reducer struct (one with static identity / combine /
        // commit methods) in ReducerWrapper<> so users don't need to type the
        // wrapper at the call site. Mirrors `.reduce()` behavior.
        if constexpr (!is_reducer_wrapper_v<F> && reducer_has_fast_path_v<F>) {
            auto wrapped = ReducerWrapper<F>{};
            auto holder = lambda_holder<decltype(wrapped), operator_type::DETERMINISTIC_REDUCE, false>(wrapped);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            auto holder = lambda_holder<F, operator_type::DETERMINISTIC_REDUCE, false>(func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }

    // Overload for op_builder to support .block()
    template<typename F, uint32_t BlockSize, uint32_t MinBlock, uint32_t MaxBlock>
    __host__ __device__ auto reduce(op_builder<F, BlockSize, MinBlock, MaxBlock> builder) {
        static_assert(::andes::is_andes_reducer_v<F>,
            "Argument to .reduce(op(...).block<...>()) is not a valid Andes reducer. "
            "See the .reduce(F) overload's diagnostic for the three accepted shapes.");
        static_assert(BlockSize <= ExecutorType::ExecutorBlockSize,
            "block size exceeds ExecutorBlockSize — reduce the block size or increase the executor's block size");
        static_assert(MaxBlock == 0 || MaxBlock <= ExecutorType::ExecutorBlockSize,
            "block_range max exceeds ExecutorBlockSize — reduce the max or increase the executor's block size");
        if constexpr (MinBlock > 0 && MaxBlock > 0) {
            constexpr uint32_t resolved = BlockSize;
            auto holder = lambda_holder<F, operator_type::REDUCE, false, ~0UL, resolved, MinBlock, MaxBlock>(builder.func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        } else {
            auto holder = lambda_holder<F, operator_type::REDUCE, false, ~0UL, BlockSize, MinBlock, MaxBlock>(builder.func);
            if constexpr (sizeof...(Holders) == 0) {
                return flow<ExecutorType, decltype(holder)>(executor, holder);
            } else {
                auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
                return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
            }
        }
    }
    
    /**
     * @brief Add a parallel iteration operation to the flow
     *
     * The functor's `operator()(ctx, args...)` returns a `DIMS<N>(...)`
     * value describing how many child tasks to spawn. Lambdas work
     * natively — no `get_dims()` member needed.
     *
     * @tparam F Lambda or functor type. operator() must return DIMS<N>.
     * @param func Iteration functor
     * @return New flow with for_each appended
     *
     * @note Not fusable - creates task boundary
     * @note Executes in parallel across all indices
     *
     * **Example** (lambda):
     * ```cpp
     * auto flow = flow(executor)
     *     .for_each([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
     *     .transform([] __device__ (auto& ctx, int x) { return wrap(x + 1); });
     * ```
     */
    template<typename F>
    __host__ __device__ auto for_each(F func) {
        if constexpr (open_group) return split_group().for_each(func);
        else return for_each_impl_(func);
    }
    template<typename F>
    __host__ __device__ auto for_each_impl_(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "for_each");
        auto holder = for_each_holder<F>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    // for_each with for_each_builder (supports .may_be_empty(), .may_smem_alloc())
    template<typename F, bool MayBeEmpty, bool MaySmemAlloc>
    __host__ __device__ auto for_each(for_each_builder<F, MayBeEmpty, MaySmemAlloc> builder) {
        if constexpr (open_group) return split_group().for_each(builder);
        else return for_each_impl_(builder);
    }
    template<typename F, bool MayBeEmpty, bool MaySmemAlloc>
    __host__ __device__ auto for_each_impl_(for_each_builder<F, MayBeEmpty, MaySmemAlloc> builder) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "for_each");
        auto holder = for_each_holder<F, (size_t)-1, 1, MayBeEmpty, MaySmemAlloc>(builder.func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }
    
    /**
     * @brief Add an aggregation operation to the flow
     * 
     * Collects values into a data structure (e.g., ConcurrentVector).
     * The aggregator functor receives each value and stores it.
     * 
     * @tparam F Aggregator functor type
     * @param func Aggregation functor
     * @return New flow with aggregation appended
     * 
     * @note Not fusable - creates task boundary
     * @note Must use thread-safe data structures
     * 
     * **Example**:
     * ```cpp
     * struct VectorAggregator {
     *     ConcurrentVector<int>* vec;
     *     
     *     template<typename Context>
     *     __device__ void operator()(Context& ctx, int value) const {
     *         vec->push_back(value);
     *     }
     * };
     * 
     * ConcurrentVector<int> results;
     * auto flow = flow(executor)
     *     .filter([](auto& ctx, int x) { return x > 0; })
     *     .aggregate(VectorAggregator{&results});
     * ```
     */
    template<typename F>
    __host__ __device__ auto aggregate(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "aggregate");
        auto holder = lambda_holder<F, operator_type::AGGREGATE, false>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Spawn-index-ordered aggregation (deterministic aggregate).
     *
     * Like `.aggregate(F)` but the output `ConcurrentVector<T>*` is populated
     * in slot-index order — i.e. element k always comes from the leaf whose
     * spawn position is k. Across runs the vector is bitwise-identical (up to
     * element type semantics), so downstream consumers can rely on a stable
     * permutation of inputs.
     *
     * Phase 1 surface: F has the same shape as `.transform()` — takes a
     * `Context&` and the upstream args, returns a single value of type T.
     * That value lands in the leaf's slot. After every leaf settles, the
     * cascade allocates a `ConcurrentVector<T>` sized to the slot count and
     * copies slots into it in order; the next operator receives the vector
     * pointer through EXTRACT_AGGREGATE_RESULT.
     *
     * Variable-count contributions per leaf and recurse-spawned subtree
     * ordering will be added in subsequent phases.
     */
    template<typename F>
    __host__ __device__ auto deterministic_aggregate(F func) {
        auto holder = lambda_holder<F, operator_type::DETERMINISTIC_AGGREGATE, false>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }
    
    /**
     * @brief Synchronize parallel tasks and forward one thread's arguments
     * 
     * Acts as a barrier - waits for all parallel tasks to complete, then
     * picks one "winning" thread and forwards its arguments unchanged to
     * the next operation. Useful for executing a single operation after
     * parallel work without reduction.
     * 
     * @return New flow with close operation appended
     * 
     * @note Not fusable - creates task boundary
     * @note Uses optimized ld_acq semantics for performance
     * 
     * **Example**:
     * ```cpp
     * auto flow = flow(executor)
     *     .for_each([](auto& ctx, int n) { return DIMS<1>(n); })
     *     .transform([](auto& ctx, int id) { 
     *         update_shared_data(id);
     *         return wrap(id);
     *     })
     *     .close()  // Wait for all updates, forward one thread's args
     *     .transform([](auto& ctx, int id) {
     *         finalize_shared_data();  // Executes once
     *         return wrap(id);
     *     });
     * ```
     */
    template<uint32_t BlockSize = 1>
    __host__ __device__ auto close() {
        auto holder = close_holder<BlockSize>{};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Set table size for subsequent aggregate_by_key operation
     */
    template<typename DimsFunctor, uint32_t BlockSize = 1>
    __host__ __device__ auto set_table_size(DimsFunctor dims_func) {
        auto holder = set_table_size_holder<DimsFunctor, BlockSize>{dims_func};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Aggregate values into hash table by key
     */
    template<typename F>
    __host__ __device__ auto aggregate_by_key(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "aggregate_by_key");
        auto holder = aggregate_by_key_holder<F>{func};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Store selected args via lambda for later retrieval by readd()
     * Lambda receives current args, returns wrap(carried_tuple, passthrough_tuple)
     */
    template<typename F>
    __host__ __device__ auto carry(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "carry");
        auto holder = lambda_holder<F, operator_type::CARRY, false>{func};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Retrieve carried args and append them to current args
     */
    template<uint32_t BlockSize = 1>
    __host__ __device__ auto readd() {
        auto holder = readd_holder<BlockSize>{};
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Execute another flow asynchronously as a nested operation
     * 
     * Launches a subflow as a separate asynchronous task. The subflow executes
     * in parallel and returns a DeviceFuture pointer that can be used by
     * subsequent operations.
     * 
     * @tparam SubHolders Operation holder types in the subflow
     * @param sub_flow The subflow to execute
     * @return New flow with subflow appended
     * 
     * @note Not fusable - creates task boundary
     * @note Enables parallel decomposition of work
     * @note Returns DeviceFuture pointer to subflow result
     * 
     * **Example**:
     * ```cpp
     * // Define subflow
     * auto sub = flow(&executor)
     *     .transform([](auto& ctx, int x) { return x * 2; })
     *     .transform([](auto& ctx, int x) { return x + 1; });
     * 
     * // Use in parent flow
     * auto parent = flow(&executor)
     *     .transform([](auto& ctx, int x) { return x + 10; })
     *     .subflow(sub)  // Returns DeviceFuture<int>*
     *     .transform([](auto& ctx, int result) { 
     *         return result * 3;  // Uses subflow result
     *     });
     * ```
     */
    template<typename... SubHolders>
    __host__ __device__ auto subflow(flow<ExecutorType, SubHolders...> sub_flow) {
        auto holder = subflow_holder<flow<ExecutorType, SubHolders...>>(sub_flow);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    // Catch-all overload — fires when the argument is not a flow<...>. Partial
    // ordering prefers the constrained overload above for any real flow.
    template<typename NotAFlow>
    __host__ __device__ auto subflow(NotAFlow&&) {
        static_assert(is_a_flow_v<NotAFlow>,
            "\n\n"
            "================================================================================\n"
            "ERROR: subflow() requires a flow<...> object, not a lambda or functor.\n"
            "--------------------------------------------------------------------------------\n"
            "Build the inner flow with flow(executor) first, then pass it in:\n"
            "  auto inner = flow(executor).transform(MyOp{}).filter(MyPred{});\n"
            "  auto outer = flow(executor).subflow(inner).transform(NextOp{});\n"
            "\n"
            "If you want to write a functor that constructs a flow on-device and submits\n"
            "it dynamically, use .device_subflow(...) instead — that one takes a functor.\n"
            "================================================================================\n");
        return *this; // unreachable on the assert path
    }
    
    /**
     * @brief Execute a user functor on device that returns a DeviceFuture*
     * 
     * The functor receives (ctx, args...) and must return a DeviceFuture<ResultTypes...>*.
     * It can construct arbitrary flows on device, submit them, and return the future.
     * The continuation receives the unwrapped result types.
     * 
     * @tparam F Functor type returning DeviceFuture<...>*
     * @param func Device functor
     * @return New flow with device_subflow appended
     * 
     * **Example**:
     * ```cpp
     * auto my_flow = flow(executor)
     *     .device_subflow([](auto& ctx, int x) __device__ {
     *         auto f = flow(ctx.executor).transform(AddOne{});
     *         auto fin = f.device_finalize();
     *         auto* future = decltype(fin)::template make_future<int>();
     *         fin.submit_with_future(ctx.round, future, x);
     *         return future;
     *     })
     *     .transform(UseResult{});  // receives int
     * ```
     */
    template<typename F>
    __host__ __device__ auto device_subflow(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "device_subflow");
        auto holder = device_subflow_holder<F>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Mid-flow device-thread load of host data the upstream selected.
     *
     * `func(ctx, args...)` returns an `andes::host_span<T>` describing what to
     * fetch; `.load()` pulls it into a fresh device buffer with a `for_each`
     * whose thread count auto-scales to the span size, and forwards an
     * `andes::device_span<T>` to the next op. It expands into native outer-chain
     * ops (transform→for_each→transform→close) — ONE executor dispatch level, no
     * nested device_subflow — so its latency tracks the flat for_each pull.
     * close() barriers the copy and forwards the device_span downstream.
     *
     *     flow(exec).transform(pick_row)
     *               .load([] __device__ (auto& c, int row) {
     *                   return andes::host_span<float>{ base + row*W, W };
     *               })                                   // -> device_span<float>
     *               .reduce(sum);
     *
     * OWNERSHIP: the device_span's buffer is global_malloc'd and handed to the
     * chain; reclaim it with andes::global_free(span.data) on-device when done.
     * NOTE: the for_each spawns up to ~2M threads in one group, so the executor
     * must support it (build with max_threads_per_task large, e.g. 1u << 31).
     * Defined out-of-line in <andes/operations/load.cuh>.
     */
    template<typename Fn>
    __host__ __device__ auto load(Fn func);
    
    /**
     * @brief Repeat a subflow while a condition is true
     * 
     * Evaluates the condition before each iteration. If true, executes the
     * body subflow. Repeats until the condition returns false.
     * 
     * @tparam ConditionFunctor Condition predicate type
     * @tparam SubHolders Operation holder types in the loop body
     * @param condition Condition functor returning bool
     * @param sub_flow Loop body subflow
     * @return New flow with while loop appended
     * 
     * @note Not fusable - creates task boundary
     * @note Condition evaluated before each iteration
     * @note Loop body receives output from previous iteration
     * 
     * **Example**:
     * ```cpp
     * // Condition: continue while value < 100
     * struct LessThan100 {
     *     template<typename Context>
     *     __device__ bool operator()(Context& ctx, int x) const {
     *         return x < 100;
     *     }
     * };
     * 
     * // Loop body: double the value
     * auto body = flow(&executor)
     *     .transform([](auto& ctx, int x) { return x * 2; });
     * 
     * // While loop
     * auto flow = flow(&executor)
     *     .transform([](auto& ctx, int x) { return x + 1; })
     *     .while_loop(LessThan100{}, body);  // Doubles until >= 100
     * ```
     */
    template<typename ConditionFunctor, typename... SubHolders>
    __host__ __device__ auto while_loop(ConditionFunctor condition, flow<ExecutorType, SubHolders...> sub_flow) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(ConditionFunctor, "while_loop");
        auto condition_holder = while_condition_holder<ConditionFunctor>(condition);
        auto body_holder = while_body_holder<flow<ExecutorType, SubHolders...>>(sub_flow);

        if constexpr (sizeof...(Holders) == 0) {
            auto new_holders = ::andes::make_tuple(condition_holder, body_holder);
            return flow<ExecutorType, decltype(condition_holder), decltype(body_holder)>(executor, new_holders);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(condition_holder, body_holder));
            return flow<ExecutorType, Holders..., decltype(condition_holder), decltype(body_holder)>(executor, new_holders);
        }
    }

    // Catch-all overload — fires when the body is not a flow<...>. Partial
    // ordering prefers the constrained overload above for any real flow body.
    template<typename ConditionFunctor, typename NotAFlow>
    __host__ __device__ auto while_loop(ConditionFunctor, NotAFlow&&) {
        static_assert(is_a_flow_v<NotAFlow>,
            "\n\n"
            "================================================================================\n"
            "ERROR: while_loop(cond, body) requires `body` to be a flow<...>, not a lambda.\n"
            "--------------------------------------------------------------------------------\n"
            "Build the loop body with flow(executor) first, then pass it in:\n"
            "  auto body = flow(executor).transform(StepFunctor{});\n"
            "  auto loop = flow(executor).while_loop(KeepGoing{}, body);\n"
            "\n"
            "The `cond` argument IS a functor (returns bool); only `body` must be a flow.\n"
            "================================================================================\n");
        return *this; // unreachable on the assert path
    }
    
    /**
     * @brief Set the number of parallel blocks for the last operation
     * 
     * Configures the last operation in the flow to execute with the specified
     * number of parallel blocks. This enables parallel execution across multiple
     * GPU blocks.
     * 
     * @tparam NewBlockSize Number of blocks (must be compile-time constant)
     * @return New flow with updated block size
     * 
     * **Example**:
     * ```cpp
     * auto flow = flow(executor)
     *     .transform([](auto& ctx, int x) { return x + 1; })
     *     .block<256>();  // Execute with 256 parallel blocks
     * ```
     */
    template<uint32_t NewBlockSize>
    __host__ __device__ auto block() {
        static_assert(sizeof...(Holders) > 0, "Cannot set block size on empty flow");
        static_assert(NewBlockSize <= ExecutorType::ExecutorBlockSize,
            "block size exceeds ExecutorBlockSize — reduce the block size or increase the executor's block size");
        return modify_last_holder_block_size<NewBlockSize>();
    }
    
    /// Mark the last operation as tunable with a block size range [Min, Max].
    /// The autotune driver in <andes/utils/submit_autotune.cuh> reads these
    /// bounds at compile time via the holder's min_block / max_block members
    /// and sweeps power-of-2 candidates inside the range.
    template<uint32_t Min, uint32_t Max>
    __host__ __device__ auto block_range() {
        static_assert(sizeof...(Holders) > 0, "Cannot set block_range on empty flow");
        static_assert(Min > 0 && Max >= Min, "block_range requires 0 < Min <= Max");
        static_assert(Max <= ExecutorType::ExecutorBlockSize,
            "block_range max exceeds ExecutorBlockSize — reduce the max or increase the executor's block size");
        // The .tune_fusion()+.block_range() conflict check lives inside
        // modify_holder_block_range below, where the iteration already
        // identifies the last holder.
        return modify_last_holder_block_range<Min, Max>();
    }

    /// Tie this op's block_size to the most recent preceding tunable holder's
    /// chosen block during a `.submit_autotune()` sweep. Keeps adjacent fusable
    /// ops (transform/filter) sharing a block size so fusion isn't broken by
    /// independent sweeps. Equivalent to plain `.transform(...)` when autotune
    /// is OFF or when no preceding `.block_range<>()` exists; the autotune
    /// driver propagates the lead's block onto this holder during regen.
    __host__ __device__ auto tune_fusion() {
        static_assert(sizeof...(Holders) > 0, "Cannot tune_fusion on empty flow");
        // Conflict check lives inside modify_holder_tied below.
        return modify_last_holder_tied();
    }

    /// Keep the preceding .transform() / .filter() out of fusion: it runs as its
    /// own task instead of being merged into one kernel with its neighbours —
    /// it fuses neither with the op after it nor into the group before it.
    /// Nothing else changes (block size, autotune and tie settings are kept).
    ///
    ///   flow(rt).transform(A{}).transform(B{}).no_fuse().transform(C{})
    ///   // tasks: [A] [B] [C]   (without .no_fuse(): one fused task [A B C])
    __host__ __device__ auto no_fuse() {
        static_assert(sizeof...(Holders) > 0, "Cannot no_fuse on empty flow");
        return modify_last_holder_no_fuse();
    }

    /// One task per element of a flow argument; the argument becomes that
    /// element, every other argument is carried along. The argument needs
    /// `.size()` and `operator[]` (aoc/andes lists, device spans, fixed arrays...).
    ///
    ///   // submit(ranges, items): (List<Range>, List<Item>)
    ///   flow(rt).partition_by<Ranges>()   // tasks: (Range, List<Item>)
    ///           .partition_by<Items>()    // tasks: (Range, Item): every pair
    ///           .filter(Contains{}).reduce(sum)
    ///
    /// partition_by<T>() picks the one argument of type T; partition_by<I>()
    /// picks argument I. Same as .for_each(size).transform(element): one
    /// fan-out, and the element pick fuses with the ops after it. An empty
    /// argument spawns nothing (the for_each is .may_be_empty()).
    template <size_t I>
    __host__ __device__ auto partition_by() {
        return partition_by_impl<detail::partition_by_index<I>>();
    }
    template <typename T>
    __host__ __device__ auto partition_by() {
        return partition_by_impl<detail::partition_by_type<T>>();
    }
    template <typename Sel>
    __host__ __device__ auto partition_by_impl() {
        return for_each(for_each_builder(detail::partition_size_fn<Sel>{}).may_be_empty())
            .transform(detail::partition_pick_fn<Sel>{});
    }

    /// Recurse coarsening SATURATION width for automatic coarsening (Lever B).
    /// Fully automatic: once the live recurse frontier (# concurrent recursive
    /// tasks this round) reaches `W`, ctx.subtask folds each child's subtree
    /// inline on one thread — via the detected reducer — instead of spawning.
    /// The user's recurse functor is UNCHANGED (no serial case). W tracks
    /// machine width, not problem size, so ONE value transfers across all input
    /// sizes. Pins W; use .saturate_range<lo,hi>() to autotune.
    template<uint32_t W>
    __host__ __device__ auto saturate() {
        static_assert(sizeof...(Holders) > 0, "Cannot set saturate on empty flow");
        return modify_last_holder_saturate<W, 0, 0>();
    }

    /// Auto-coarsen with NO width to tune: fold at the executor's runtime-
    /// detected saturation knee (per-round clocks rise above the flat dispatch
    /// floor). This is the size-independent, knob-free coarsening. It is opt-in
    /// per flow (not the silent default) because coarsening a body whose result
    /// depends on distinct per-node execution context — e.g. ctx.get_task_id() —
    /// is unsafe: a folded subtree has no per-node id. Calling .saturate()
    /// asserts the recurse body is fold-safe (pure recurrence). 0xFFFFFFFF =
    /// the "auto" sentinel width.
    __host__ __device__ auto saturate() {
        static_assert(sizeof...(Holders) > 0, "Cannot set saturate on empty flow");
        return modify_last_holder_saturate<0xFFFFFFFFu, 0, 0>();
    }

    /// Mark the recurse saturation width tunable over [Min,Max]; the autotune
    /// driver sweeps it as a second axis alongside block size.
    template<uint32_t Min, uint32_t Max>
    __host__ __device__ auto saturate_range() {
        static_assert(sizeof...(Holders) > 0, "Cannot set saturate_range on empty flow");
        static_assert(Min > 0 && Max >= Min, "saturate_range requires 0 < Min <= Max");
        return modify_last_holder_saturate<Min, Min, Max>();
    }

    /// Board batching for the FRONTIER operator: each frontier thread processes
    /// G contiguous entries, so the controller launches G× fewer blocks. This
    /// amortizes per-entry dispatch on the wide BFS rounds — the frontier analog
    /// of a hand-rolled wavefront's GRAIN. Pairs well with .saturate() (fatter,
    /// cheaper BFS prefix before the DFS switch). Applies to block_size==1.
    template<uint32_t G>
    __host__ __device__ auto grain() {
        static_assert(sizeof...(Holders) > 0, "Cannot set grain on empty flow");
        static_assert(G > 0, "grain must be >= 1");
        return modify_last_holder_grain<G>();
    }

private:
    // Helper to modify last holder's block_size
    template<uint32_t NewBlockSize, size_t... Is>
    __host__ __device__ auto modify_last_impl_block(std::index_sequence<Is...>) {
        constexpr size_t last_idx = sizeof...(Holders) - 1;
        auto new_holders = ::andes::make_tuple(modify_holder_block<NewBlockSize, Is, last_idx>(holders.template get<Is>())...);
        return flow<ExecutorType, decltype(modify_holder_block<NewBlockSize, Is, last_idx>(holders.template get<Is>()))...>(
            executor, modify_holder_block<NewBlockSize, Is, last_idx>(holders.template get<Is>())...
        );
    }
    
    template<uint32_t NewBlockSize>
    __host__ __device__ auto modify_last_holder_block_size() {
        return modify_last_impl_block<NewBlockSize>(std::index_sequence_for<Holders...>{});
    }

    // ── Saturate (Lever B) — mirrors the block-size modify path ────────────
    template<uint32_t W, uint32_t MinW, uint32_t MaxW, size_t Idx, size_t LastIdx, typename H>
    __host__ __device__ auto modify_holder_saturate(H holder) {
        // Saturate applies to the RECURSE holder (Lever B fold) or the FRONTIER
        // holder (undersaturation local-expansion); rebuild it preserving all
        // other params (incl. block size), set the saturate width. Every other
        // holder passes through untouched.
        if constexpr (Idx == LastIdx && H::operation == operator_type::RECURSE) {
            return lambda_holder<decltype(holder.lambda), H::operation, H::fusable,
                H::metadata_slot, H::block_size, H::min_block, H::max_block, H::is_tied,
                W, MinW, MaxW>(holder.lambda);
        } else if constexpr (Idx == LastIdx && H::operation == operator_type::FRONTIER) {
            // Frontier reuses the same .saturate<W>() / .saturate() surface. Only
            // W is carried (the undersaturation width / auto sentinel); MinW/MaxW
            // (recurse autotune range) don't apply to frontier. Preserve grain.
            return frontier_holder<typename H::lambda_type, typename H::capacity_functor_type,
                H::block_size, W, H::grain>(holder.lambda, holder.capacity_func);
        } else {
            return holder;
        }
    }

    template<uint32_t W, uint32_t MinW, uint32_t MaxW, size_t... Is>
    __host__ __device__ auto modify_last_impl_saturate(std::index_sequence<Is...>) {
        constexpr size_t last_idx = sizeof...(Holders) - 1;
        return flow<ExecutorType, decltype(modify_holder_saturate<W, MinW, MaxW, Is, last_idx>(holders.template get<Is>()))...>(
            executor, modify_holder_saturate<W, MinW, MaxW, Is, last_idx>(holders.template get<Is>())...
        );
    }

    template<uint32_t W, uint32_t MinW, uint32_t MaxW>
    __host__ __device__ auto modify_last_holder_saturate() {
        return modify_last_impl_saturate<W, MinW, MaxW>(std::index_sequence_for<Holders...>{});
    }

    // ── Grain (frontier board batching) — mirrors the saturate modify path ──
    template<uint32_t G, size_t Idx, size_t LastIdx, typename H>
    __host__ __device__ auto modify_holder_grain(H holder) {
        // Grain applies only to the FRONTIER holder; rebuild it preserving all
        // other params (block size, saturate), set grain. Everything else passes
        // through untouched.
        if constexpr (Idx == LastIdx && H::operation == operator_type::FRONTIER) {
            return frontier_holder<typename H::lambda_type, typename H::capacity_functor_type,
                H::block_size, H::saturate, G>(holder.lambda, holder.capacity_func);
        } else {
            return holder;
        }
    }

    template<uint32_t G, size_t... Is>
    __host__ __device__ auto modify_last_impl_grain(std::index_sequence<Is...>) {
        constexpr size_t last_idx = sizeof...(Holders) - 1;
        return flow<ExecutorType, decltype(modify_holder_grain<G, Is, last_idx>(holders.template get<Is>()))...>(
            executor, modify_holder_grain<G, Is, last_idx>(holders.template get<Is>())...
        );
    }

    template<uint32_t G>
    __host__ __device__ auto modify_last_holder_grain() {
        return modify_last_impl_grain<G>(std::index_sequence_for<Holders...>{});
    }

    template<uint32_t NewBlockSize, size_t Idx, size_t LastIdx, typename H>
    __host__ __device__ auto modify_holder_block(H holder) {
        if constexpr (Idx == LastIdx) {
            if constexpr (H::operation == operator_type::FRONTIER) {
                return frontier_holder<typename H::lambda_type, typename H::capacity_functor_type, NewBlockSize, H::saturate, H::grain>(holder.lambda, holder.capacity_func);
            } else if constexpr (H::operation == operator_type::WAVE) {
                return wave_holder<typename H::lambda_type, typename H::selector_type, NewBlockSize>(holder.lambda, holder.selector);
            } else if constexpr (H::operation == operator_type::FOR_EACH) {
                // Rebuild as for_each_holder (NOT lambda_holder) so .block<N>() on
                // a for_each preserves its for_each-specific traits (may_be_empty,
                // may_smem_alloc). Falling through to the generic lambda_holder
                // branch below would drop those members and break the FOR_EACH
                // handler (e.g. its `!holder.may_be_empty` check).
                return for_each_holder<std::decay_t<decltype(holder.lambda)>, H::metadata_slot,
                                       NewBlockSize, H::may_be_empty, H::may_smem_alloc>(holder.lambda);
            } else if constexpr (requires { holder.lambda; }) {
                return lambda_holder<decltype(holder.lambda), H::operation, H::fusable, H::metadata_slot, NewBlockSize, 0, 0>(holder.lambda);
            } else if constexpr (H::operation == operator_type::CLOSE) {
                return close_holder<NewBlockSize>{};
            } else if constexpr (H::operation == operator_type::CLOSE_PASSTHROUGH) {
                return close_passthrough_holder<NewBlockSize>{};
            } else {
                // For other holders without lambda, return as-is (shouldn't happen)
                return holder;
            }
        } else {
            return holder;
        }
    }

    // Helper to modify last holder's block_range (autotune)
    template<uint32_t Min, uint32_t Max>
    __host__ __device__ auto modify_last_holder_block_range() {
        return modify_last_impl_block_range<Min, Max>(std::index_sequence_for<Holders...>{});
    }

    template<uint32_t Min, uint32_t Max, size_t... Is>
    __host__ __device__ auto modify_last_impl_block_range(std::index_sequence<Is...>) {
        constexpr size_t last_idx = sizeof...(Holders) - 1;
        return flow<ExecutorType, decltype(modify_holder_block_range<Min, Max, Is, last_idx>(holders.template get<Is>()))...>(
            executor, modify_holder_block_range<Min, Max, Is, last_idx>(holders.template get<Is>())...
        );
    }

    template<uint32_t Min, uint32_t Max, size_t Idx, size_t LastIdx, typename H>
    __host__ __device__ auto modify_holder_block_range(H holder) {
        if constexpr (Idx == LastIdx) {
            // (3) Conflict check: tying happens first, then block_range —
            // reject the combo with a clean static_assert.
            if constexpr (requires { H::is_tied; }) {
                static_assert(!H::is_tied,
                    "\n\n================================================================================\n"
                    "ERROR: Cannot combine .tune_fusion() and .block_range<>() on the same op.\n"
                    "--------------------------------------------------------------------------------\n"
                    "Use ONE of:\n"
                    "  .block_range<MIN, MAX>()  — independent tuning axis\n"
                    "  .tune_fusion()            — pin block to the preceding lead\n"
                    "================================================================================\n");
            }
            if constexpr (H::operation == operator_type::FRONTIER) {
                constexpr uint32_t resolved = Min;
                return frontier_holder<typename H::lambda_type, typename H::capacity_functor_type, resolved, H::saturate, H::grain>(holder.lambda, holder.capacity_func);
            } else if constexpr (H::operation == operator_type::WAVE) {
                constexpr uint32_t resolved = Min;
                return wave_holder<typename H::lambda_type, typename H::selector_type, resolved>(holder.lambda, holder.selector);
            } else if constexpr (requires { holder.lambda; }) {
                constexpr uint32_t resolved = Min;
                return lambda_holder<decltype(holder.lambda), H::operation, H::fusable, H::metadata_slot, resolved, Min, Max>(holder.lambda);
            } else {
                return holder;
            }
        } else {
            return holder;
        }
    }

    // Helper to mark the last holder as .no_fuse() (wraps its functor).
    __host__ __device__ auto modify_last_holder_no_fuse() {
        return modify_last_impl_no_fuse(std::index_sequence_for<Holders...>{});
    }

    template<size_t... Is>
    __host__ __device__ auto modify_last_impl_no_fuse(std::index_sequence<Is...>) {
        constexpr size_t last_idx = sizeof...(Holders) - 1;
        return flow<ExecutorType, decltype(modify_holder_no_fuse<Is, last_idx>(holders.template get<Is>()))...>(
            executor, modify_holder_no_fuse<Is, last_idx>(holders.template get<Is>())...
        );
    }

    template<size_t Idx, size_t LastIdx, typename H>
    __host__ __device__ auto modify_holder_no_fuse(H holder) {
        if constexpr (Idx == LastIdx) {
            constexpr bool is_transform_or_filter =
                H::operation == operator_type::TRANSFORM || H::operation == operator_type::FILTER;
            static_assert(is_transform_or_filter,
                "\n\n================================================================================\n"
                "ERROR: .no_fuse() applies to the .transform() or .filter() right before it.\n"
                "--------------------------------------------------------------------------------\n"
                "Other operators either never fuse (for_each, reduce, close, subflow, ...) or are\n"
                "whole-group primitives (scan, sort, reduce_by_key).\n"
                "================================================================================\n");
            if constexpr (!is_transform_or_filter) {
                return holder;
            } else if constexpr (!requires { holder.lambda; }) {
                static_assert(requires { holder.lambda; },
                    ".no_fuse() needs a functor or lambda .transform()/.filter(), not a function-pointer one");
                return holder;
            } else if constexpr (H::no_fuse) {
                return holder;   // already marked
            } else {
                using F = std::decay_t<decltype(holder.lambda)>;
                return lambda_holder<detail::no_fuse_fn<F>, H::operation, H::fusable,
                    H::metadata_slot, H::block_size, H::min_block, H::max_block, H::is_tied,
                    H::saturate, H::min_saturate, H::max_saturate>(detail::no_fuse_fn<F>{holder.lambda});
            }
        } else {
            return holder;
        }
    }

    // Helper to mark the last holder as tied-to-prev (for .tune_fusion()).
    __host__ __device__ auto modify_last_holder_tied() {
        return modify_last_impl_tied(std::index_sequence_for<Holders...>{});
    }

    template<size_t... Is>
    __host__ __device__ auto modify_last_impl_tied(std::index_sequence<Is...>) {
        constexpr size_t last_idx = sizeof...(Holders) - 1;
        return flow<ExecutorType, decltype(modify_holder_tied<Is, last_idx>(holders.template get<Is>()))...>(
            executor, modify_holder_tied<Is, last_idx>(holders.template get<Is>())...
        );
    }

    template<size_t Idx, size_t LastIdx, typename H>
    __host__ __device__ auto modify_holder_tied(H holder) {
        if constexpr (Idx == LastIdx) {
            // (3) Same op cannot be both .block_range and .tune_fusion.
            if constexpr (requires { H::is_tunable; }) {
                static_assert(!H::is_tunable,
                    "\n\n================================================================================\n"
                    "ERROR: Cannot combine .block_range<>() and .tune_fusion() on the same op.\n"
                    "--------------------------------------------------------------------------------\n"
                    "Use ONE of:\n"
                    "  .block_range<MIN, MAX>()  — independent tuning axis\n"
                    "  .tune_fusion()            — pin block to the preceding lead\n"
                    "================================================================================\n");
            }
            if constexpr (requires { holder.lambda; } &&
                          H::operation != operator_type::FRONTIER &&
                          H::operation != operator_type::WAVE) {
                // Only lambda_holder is annotated as tied. Frontier/wave
                // have their own holders and don't fuse with neighbors.
                return lambda_holder<
                    decltype(holder.lambda), H::operation, H::fusable,
                    H::metadata_slot, H::block_size, H::min_block, H::max_block,
                    /*TiedToPrev=*/true>(holder.lambda);
            } else {
                return holder;
            }
        } else {
            return holder;
        }
    }

public:

    /**
     * @brief Self-referential task submission for divide-and-conquer patterns.
     *
     * Runs @p func once per task. The functor may spawn child tasks via
     * `ctx.subtask(Functor{}, args...)`; each child re-enters the recurse stage
     * with the new arguments, inheriting the parent's reducer, future, and
     * carry state. The chain continues into the next flow stage after every
     * task (parent and children) finishes its own functor body.
     *
     * Use `recurse` when the recursion *shape* is dynamic but the per-step
     * operation is fixed. For runtime-decided flow *structure* (different
     * operators per branch), use `device_subflow` instead.
     *
     * @code
     * struct BinaryTreeRecurse {
     *     template<typename Ctx>
     *     __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t depth) const {
     *         if (depth > 0) {
     *             ctx.subtask(BinaryTreeRecurse{}, depth - 1);
     *             ctx.subtask(BinaryTreeRecurse{}, depth - 1);
     *         }
     *         return wrap(depth);
     *     }
     * };
     *
     * flow(executor)
     *     .recurse(BinaryTreeRecurse{})
     *     .reduce(andes::sum_reducer<uint64_t>());
     * @endcode
     *
     * Not fusable (creates a task boundary).
     */
    template<typename F>
    __host__ __device__ auto recurse(F func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "recurse");
        auto holder = lambda_holder<F, operator_type::RECURSE, false>(func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Device-side iteration: run @p func as one grid per wave, chained by
     * CDP2 tail launch instead of executor rounds.
     *
     * The first wave runs with the launching task's thread count and the entry
     * arguments. After each wave, `selector(Args&... args)` runs: it may update
     * the carried arguments in place and returns the next wave's thread count
     * (`0` ends the wave). Each wave starts after the previous one completed.
     * When the wave ends, the next operator receives one task with the final
     * arguments. Compared to `recurse`, `wave` avoids controller rounds, queue
     * insertions and per-task allocation.
     *
     * @param func     Functor `__device__ CudaTuple<> (Ctx& ctx, Args...)`; the
     *                 context is a @ref WaveContext and the return value is ignored.
     * @param selector Light (default) or `wave_static(sel)`: evaluated ahead of
     *                 time for batches of up to 32 waves, so it must depend only
     *                 on the carried arguments. `wave_sync(sel)`: runs on the last
     *                 finishing block after a device-wide fence; use it when the
     *                 selector reads state the wave wrote. Light/static selectors
     *                 use the multi-function machinery (ANDES_WAVE_SINGLE_VIA_MULTI).
     *
     * For several functions see the overload below and `wave_phases()`.
     *
     * Not fusable.
     */
    template<typename F, typename S>
    __host__ __device__ auto wave(F func, S selector) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "wave");
        auto holder = wave_holder<F, S>(func, selector);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    /**
     * @brief Multi-function wave in a fixed cycle: A -> B -> ... -> A -> B -> ...
     *
     * `.wave(A, a_sel, B, b_sel, ...)`: when the cycle reaches a function, its
     * selector `(Args&...) -> uint32_t` returns that phase's thread count (0 stops
     * the wave). Each function compiles to its own kernel; the order is fixed at
     * compile time. Wrap a selector in wave_sync() if it reads what the previous
     * phase wrote. For a schedule that picks the function each phase, use
     * `.wave(wave_phases(A, B, ...), schedule)` with `schedule(Args&...) -> WaveStep`.
     */
    template<typename F0, typename S0, typename F1, typename S1, typename... Rest>
    __host__ __device__ auto wave(F0 f0, S0 s0, F1 f1, S1 s1, Rest... rest) {
        static_assert(sizeof...(Rest) % 2 == 0,
            "wave(A, a_sel, B, b_sel, ...): functions and selectors come in pairs");
        auto all = CudaTuple<F0, S0, F1, S1, Rest...>(f0, s0, f1, s1, rest...);
        constexpr size_t N = (4 + sizeof...(Rest)) / 2;
        return [&]<size_t... Is>(std::index_sequence<Is...>) {
            using Cycle = WaveCycle<std::decay_t<decltype(all.template get<2 * Is + 1>())>...>;
            return this->wave(wave_phases(all.template get<2 * Is>()...),
                              Cycle{CudaTuple<std::decay_t<decltype(all.template get<2 * Is + 1>())>...>(
                                  all.template get<2 * Is + 1>()...)});
        }(std::make_index_sequence<N>{});
    }

    /**
     * @brief Double-buffered frontier for fan-out patterns (BFS, SSSP, tree traversal).
     *
     * Each round, threads process entries from the current buffer and write new
     * entries into the next buffer via `ctx.spawn(args...)` or
     * `ctx.reserve(n)` + `ctx.write(idx, args...)`. A controller kernel swaps
     * buffers and relaunches via CDP2 tail-launch — no executor round-trip,
     * no per-task heap allocation.
     *
     * @param func          Functor with signature `__device__ CudaTuple<> (Ctx& ctx, Args...)`.
     *                      Context is a @ref FrontierContext (`spawn`, `reserve`,
     *                      `write`, `kill_task`). Entries that do not call
     *                      `ctx.kill_task()` produce continuation tasks into the
     *                      next flow stage.
     * @param capacity_func Functor returning the `uint32_t` capacity of the next
     *                      frontier buffer, given the current frontier's arguments.
     *                      Prefer an upper bound — over-allocating is cheap; under-
     *                      allocating asserts in debug builds.
     *
     * Not fusable. Prefer `ctx.reserve(n)` + a loop of `ctx.write()` over
     * repeated `ctx.spawn()` calls when each entry spawns multiple children —
     * it collapses N atomics into one.
     */
    template<typename F, typename CF>
    __host__ __device__ auto frontier(F func, CF capacity_func) {
        ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "frontier");
        auto holder = frontier_holder<F, CF>(func, capacity_func);
        if constexpr (sizeof...(Holders) == 0) {
            return flow<ExecutorType, decltype(holder)>(executor, holder);
        } else {
            auto new_holders = tuple_cat(holders, ::andes::make_tuple(holder));
            return flow<ExecutorType, Holders..., decltype(holder)>(executor, new_holders);
        }
    }

    // Convert flow to CudaTuple chain
    __host__ __device__ auto to_chain() const {
        return holders;
    }
    
    // Submit flow to executor with initial arguments
    template<typename... Args>
    __device__ void submit(uint32_t round, Args... args);

    // Device-side finalize: allocates TaskPath on device via global_malloc
    // Returns a DeviceFinalizedFlow handle for device-side submission.
    __device__ auto device_finalize() -> DeviceFinalizedFlow<flow<ExecutorType, Holders...>, ExecutorType>;
    
    // Finalize flow for execution (executor already stored with type).
    // Smem = per-flow declared dynamic-smem size (set via .smem<N>()); the
    // default flow_smem_unset preserves the executor's runtime smem_bytes.
    template<uint32_t Smem = flow_smem_unset>
    auto finalize() {
        if constexpr (open_group) return this->close().template finalize<Smem>();   // auto-close the open group
        else return finalize_impl_<Smem>();
    }
    template<uint32_t Smem = flow_smem_unset>
    auto finalize_impl_() {
        static_assert(sizeof...(Holders) > 0,
            "\n\n"
            "================================================================================\n"
            "ERROR: finalize() called on an empty flow.\n"
            "--------------------------------------------------------------------------------\n"
            "Add at least one operator before .finalize() — e.g. .transform(...),\n"
            ".filter(...), .for_each(...), .reduce(...), .aggregate(...), etc.\n"
            "================================================================================\n");
        return FinalizedFlow<flow<ExecutorType, Holders...>, ExecutorType, Smem>(*this, executor);
    }

    // Finalize flow with automatic future completion
    template<uint32_t Smem = flow_smem_unset>
    auto finalize_with_result() {
        if constexpr (open_group) return this->close().template finalize_with_result<Smem>();
        else return finalize_with_result_impl_<Smem>();
    }
    template<uint32_t Smem = flow_smem_unset>
    auto finalize_with_result_impl_() {
        static_assert(sizeof...(Holders) > 0,
            "\n\n"
            "================================================================================\n"
            "ERROR: finalize_with_result() called on an empty flow.\n"
            "--------------------------------------------------------------------------------\n"
            "Add at least one operator before .finalize_with_result() — e.g. .transform(...),\n"
            ".filter(...), .for_each(...), .reduce(...), .aggregate(...), etc. To retrieve a\n"
            "result the flow must produce one (usually via .reduce or .aggregate).\n"
            "================================================================================\n");
        // Check if last holder is a subflow
        if constexpr (sizeof...(Holders) > 0) {
            using LastHolder = andes::pack_element_t<sizeof...(Holders) - 1, Holders...>;
            if constexpr (LastHolder::operation == operator_type::SUBFLOW) {
                // Add a passthrough transform after the subflow
                auto flow_with_passthrough = this->transform(PassthroughTransform{});
                return flow_with_passthrough.template finalize_with_result<Smem>();
            } else {
                return FinalizedFlowWithResult<flow<ExecutorType, Holders...>, ExecutorType, Smem>(*this, executor);
            }
        } else {
            return FinalizedFlowWithResult<flow<ExecutorType, Holders...>, ExecutorType, Smem>(*this, executor);
        }
    }

    /// Declare this flow's per-launch dynamic shared-memory size for the typed
    /// (close/transform/filter) fast-path kernels. Terminal modifier: call after
    /// all operators, then .finalize()/.finalize_with_result() on the result.
    ///
    ///   flow(exec).transform(f).close<256>().smem<0>().finalize_with_result();
    ///
    /// N == 0 launches the typed kernel with ZERO dynamic smem — the only way to
    /// reach full CDP2 occupancy (8/8 on sm_90) — valid iff the functors never
    /// call ctx.allocate() (otherwise the allocator's capacity is 0 and
    /// ctx.allocate() traps). N > 0 sizes the reservation + allocator exactly.
    /// Not declaring .smem<N>() keeps the conservative executor smem_bytes.
    template<uint32_t N>
    __host__ __device__ auto smem() const {
        static_assert(sizeof...(Holders) > 0, "Cannot set .smem<N>() on an empty flow");
        return FlowSmemModifier<flow<ExecutorType, Holders...>, N>(*this);
    }

private:

public:
};

// flow(rt) for an andes::runtime: deduce the flow's executor type from the runtime.
template<typename R>
    requires requires(R& r) { typename R::executor_type; { r.executor() } -> std::same_as<typename R::executor_type*>; }
flow(R&) -> flow<typename R::executor_type>;

// Helper to calculate fusable group size at compile time
template<size_t Index, typename... Holders>
constexpr size_t get_fusable_group_size() {
    if constexpr (Index >= sizeof...(Holders)) {
        return 0;
    } else {
        using current_type = andes::pack_element_t<Index, Holders...>;
        if constexpr (current_type::fusable && (Index + 1 < sizeof...(Holders))) {
            using next_type = andes::pack_element_t<Index + 1, Holders...>;
            // Check if can fuse with next (both fusable + matching block/tile)
            if constexpr (CanFuse<current_type, next_type>::value) {
                return 1 + get_fusable_group_size<Index + 1, Holders...>();
            } else if constexpr (!next_type::fusable && 
                                 next_type::operation != operator_type::WHILE_CONDITION &&
                                 SizesMatch<current_type, next_type>::value) {
                // Non-fusable terminator with matching sizes (but not while_condition)
                return 2; // current + terminator
            } else {
                // Cannot include next (size mismatch or while_condition)
                return 1;
            }
        } else {
            return 1;
        }
    }
}

// Fusion function that groups fusable operations
template<typename... Holders>
__host__ __device__ auto fusion(CudaTuple<Holders...> chain) {
    return fusion_impl(chain, std::index_sequence_for<Holders...>{});
}

// Implementation helper
// Fusion plan: group start/size for every fused group, computed by a constexpr
// loop that applies exactly the legacy rules (membership as in
// collect_fusable_impl, advance as in get_fusable_group_size). The groups are
// then built by one index expansion, so instantiation depth is O(1) in the
// chain length (the legacy recursive builders below remain for the
// ANDES_LONGCHAIN_EQUIV_CHECK equivalence check).
template<typename... Holders>
struct FusionPlan {
    static constexpr size_t N = sizeof...(Holders);
    template<size_t I> static constexpr bool can_fuse_next() {
        if constexpr (I + 1 < N) return CanFuse<andes::pack_element_t<I, Holders...>, andes::pack_element_t<I + 1, Holders...>>::value;
        else return false;
    }
    template<size_t I> static constexpr bool sizes_match_next() {
        if constexpr (I + 1 < N) return SizesMatch<andes::pack_element_t<I, Holders...>, andes::pack_element_t<I + 1, Holders...>>::value;
        else return false;
    }
    struct plan_t { std::array<size_t, N + 1> start{}; std::array<size_t, N + 1> size{}; size_t count = 0; };
    template<size_t... I>
    static constexpr plan_t make(std::index_sequence<I...>) {
        constexpr bool fus[] = {andes::pack_element_t<I, Holders...>::fusable..., false};
        constexpr bool wc[]  = {(andes::pack_element_t<I, Holders...>::operation == operator_type::WHILE_CONDITION)..., false};
        constexpr bool cf[]  = {can_fuse_next<I>()..., false};
        constexpr bool sm[]  = {sizes_match_next<I>()..., false};
        auto advance = [&](size_t j) -> size_t {          // == get_fusable_group_size<j>()
            size_t cnt = 0;
            while (true) {
                if (j >= N) return cnt;
                if (fus[j] && j + 1 < N) {
                    if (cf[j]) { ++cnt; ++j; continue; }
                    if (!fus[j + 1] && !wc[j + 1] && sm[j]) return cnt + 2;
                    return cnt + 1;
                }
                return cnt + 1;
            }
        };
        auto members = [&](size_t j) -> size_t {          // == size of collect_fusable_group<j>()
            size_t sz = 1;
            while (fus[j] && j + 1 < N) {
                if (wc[j + 1]) return sz;
                if (cf[j]) { ++sz; ++j; continue; }
                if (!fus[j + 1] && sm[j]) return sz + 1;
                return sz;
            }
            return sz;
        };
        plan_t p{};
        size_t i = 0;
        while (i < N) {
            size_t sz = fus[i] ? members(i) : 1, adv = fus[i] ? advance(i) : 1;
            p.start[p.count] = i; p.size[p.count] = sz; ++p.count;
            i += adv;
        }
        return p;
    }
    static constexpr plan_t plan = make(std::index_sequence_for<Holders...>{});

    template<size_t G, size_t... J>
    __host__ __device__ static auto group(const CudaTuple<Holders...>& chain, std::index_sequence<J...>) {
        return CudaTuple<andes::pack_element_t<plan.start[G] + J, Holders...>...>(chain.template get<plan.start[G] + J>()...);
    }
    template<size_t... G>
    __host__ __device__ static auto build(const CudaTuple<Holders...>& chain, std::index_sequence<G...>) {
        return CudaTuple<decltype(group<G>(chain, std::make_index_sequence<plan.size[G]>{}))...>(
            group<G>(chain, std::make_index_sequence<plan.size[G]>{})...);
    }
};

template<typename... Holders, size_t... Is>
__host__ __device__ auto fusion_impl(CudaTuple<Holders...> chain, std::index_sequence<Is...>) {
    using P = FusionPlan<Holders...>;
#ifdef ANDES_LONGCHAIN_EQUIV_CHECK
    static_assert(std::is_same_v<decltype(P::build(chain, std::make_index_sequence<P::plan.count>{})),
                                 decltype(build_fusion_groups<0>(chain, CudaTuple<>{}))>, "fusion grouping mismatch");
#endif
    return P::build(chain, std::make_index_sequence<P::plan.count>{});
}

// Recursive fusion group builder
template<size_t Index, typename... Holders, typename... Groups>
__host__ __device__ auto build_fusion_groups(CudaTuple<Holders...> chain, CudaTuple<Groups...> groups) {
    ANDES_DEBUG_PRINT("build_fusion_groups: Index=%lu, total_holders=%lu, current_groups=%lu\n", 
           Index, sizeof...(Holders), sizeof...(Groups));
    
    if constexpr (Index >= sizeof...(Holders)) {
        // End of chain
        ANDES_DEBUG_PRINT("  -> End of chain, returning %lu groups\n", sizeof...(Groups));
        return groups;
    } else {
        using current_type = andes::pack_element_t<Index, Holders...>;
        
        ANDES_DEBUG_PRINT("  -> Current holder: fusable=%d, block=%u\n",
               (int)current_type::fusable, current_type::block_size);
        
        if constexpr (current_type::fusable) {
            // Start new fusable group - collect until non-fusable or end
            auto fusable_group = collect_fusable_group<Index>(chain);
            constexpr size_t group_size = get_fusable_group_size<Index, Holders...>();
            ANDES_DEBUG_PRINT("  -> Collected fusable group of size %lu, advancing to Index=%lu\n", 
                   group_size, Index + group_size);
            auto new_groups = tuple_cat(groups, ::andes::make_tuple(fusable_group));
            return build_fusion_groups<Index + group_size>(chain, new_groups);
        } else {
            // Non-fusable operation - single element group
            ANDES_DEBUG_PRINT("  -> Non-fusable, creating single-element group, advancing to Index=%lu\n", Index + 1);
            auto current_holder = chain.template get<Index>();
            auto single_group = ::andes::make_tuple(current_holder);
            auto new_groups = tuple_cat(groups, ::andes::make_tuple(single_group));
            return build_fusion_groups<Index + 1>(chain, new_groups);
        }
    }
}

// Collect consecutive fusable operations into a group
template<size_t StartIndex, typename... Holders>
__host__ __device__ auto collect_fusable_group(CudaTuple<Holders...> chain) {
    return collect_fusable_impl<StartIndex, StartIndex>(chain, CudaTuple<>{});
}

template<size_t StartIndex, size_t CurrentIndex, typename... Holders, typename... GroupHolders>
__host__ __device__ auto collect_fusable_impl(CudaTuple<Holders...> chain, CudaTuple<GroupHolders...> group) {
    if constexpr (CurrentIndex >= sizeof...(Holders)) {
        // End of chain
        return group;
    } else {
        auto current_holder = chain.template get<CurrentIndex>();
        auto new_group = tuple_cat(group, ::andes::make_tuple(current_holder));
        
        ANDES_DEBUG_PRINT("collect_fusable_impl: Index=%lu, current fusable=%d block=%u\n",
               CurrentIndex, (int)decltype(current_holder)::fusable,
               decltype(current_holder)::block_size);
        
        if constexpr (decltype(current_holder)::fusable && (CurrentIndex + 1 < sizeof...(Holders))) {
            // Current is fusable, check next
            auto next_holder = chain.template get<CurrentIndex + 1>();
            using CurrentType = decltype(current_holder);
            using NextType = decltype(next_holder);
            
            ANDES_DEBUG_PRINT("Fusion check: current block=%u, next fusable=%d block=%u, sizes_match=%d\n",
                   CurrentType::block_size,
                   (int)NextType::fusable,
                   NextType::block_size,
                   (int)SizesMatch<CurrentType, NextType>::value);
            
            if constexpr (NextType::operation == operator_type::WHILE_CONDITION) {
                // while_condition must never be fused - stop here
                ANDES_DEBUG_PRINT("  -> Stopping fusion before while_condition\n");
                return new_group;
            } else if constexpr (CanFuse<CurrentType, NextType>::value) {
                // Both fusable with matching sizes, continue collecting
                return collect_fusable_impl<StartIndex, CurrentIndex + 1>(chain, new_group);
            } else if constexpr (!NextType::fusable && 
                                 SizesMatch<CurrentType, NextType>::value) {
                // Next is non-fusable but sizes match, include it as terminator
                ANDES_DEBUG_PRINT("  -> Including non-fusable as terminator (sizes match)\n");
                auto final_group = tuple_cat(new_group, ::andes::make_tuple(next_holder));
                return final_group;
            } else {
                // Sizes don't match, stop here.
                ANDES_DEBUG_PRINT(
                    "  -> Stopping fusion due to block/tile mismatch, returning group with %lu holders\n",
                    new_group.size());
                return new_group;
            }
        } else {
            // Current is non-fusable or end of chain
            ANDES_DEBUG_PRINT("  -> Non-fusable or end of chain, returning group with %lu holders\n", new_group.size());
            return new_group;
        }
    }
}

// Forward declare FinalizedFlow (default DeclaredSmem already given above)
template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem>
class FinalizedFlow;

// Forward declare TaskPath (DeclaredSmem default lives here; the definition in
// task_path.cuh must NOT repeat it)
template<typename FlowType, typename ExecutorType, uint32_t DeclaredSmem = flow_smem_unset>
class TaskPath;

/**
 * @brief Device-side finalized flow handle
 * 
 * Lightweight wrapper holding a heap-allocated TaskPath and executor pointer.
 * Created by flow::device_finalize(). Can submit tasks from device code
 * with or without result futures.
 */
template<typename FlowType, typename ExecutorType>
struct DeviceFinalizedFlow {
    using TaskPathType = TaskPath<FlowType, ExecutorType>;
    
    TaskPathType* task_path;
    ExecutorType* executor;

    /// Give this device-built flow its own stop scope (utils/stop_token.cuh).
    __device__ DeviceFinalizedFlow& set_stop_token(stop_token tok) {
        task_path->stop_own_ = tok.state;
        task_path->stop_ = tok.state;
        return *this;
    }

    /**
     * @brief Submit from inside a running task: takes the round from `ctx` and
     * inherits the launching flow's stop scope (unless set_stop_token gave this
     * flow its own). Prefer these over the round-taking forms in device_subflow.
     */
    template<typename Ctx, typename... Args>
    __device__ void submit_from(Ctx& ctx, Args... args) {
        task_path->inherit_stop(ctx.get_stop_token().state);
        submit(ctx.round, args...);
    }
    template<typename Ctx, typename FutureType, typename... Args>
    __device__ void submit_with_future_from(Ctx& ctx, FutureType* future, Args... args) {
        task_path->inherit_stop(ctx.get_stop_token().state);
        submit_with_future(ctx.round, future, args...);
    }

    /**
     * @brief Submit flow (fire-and-forget, no result)
     *
     * If input args contain unready futures, the task is deferred
     * to the holder queue until ready.
     */
    template<typename... Args>
    __device__ void submit(uint32_t round, Args... args) {
        task_path->set_executor(executor, round);
        auto* task = task_path->template getNextTask<0>(make_arg_pack(args...), DIMS<1>(1), true);
        if (task) {
            submit_or_defer_or_inline(task, round);
        }
    }

    /**
     * @brief Submit flow with a DeviceFuture for output result retrieval
     *
     * The last task in the flow will automatically write its output
     * to the provided future. If input args contain unready futures,
     * the task is deferred to the holder queue until ready.
     */
    template<typename FutureType, typename... Args>
    __device__ void submit_with_future(uint32_t round, FutureType* future, Args... args) {
        task_path->set_executor(executor, round);
        using InitialArgsTuple = CudaTuple<Args...>;
        auto* task = task_path->template createNextTask<0, InitialArgsTuple>(
            make_arg_pack(args...), DIMS<1>(1), nullptr, (void*)future, nullptr, nullptr, true);
        if (task) {
            submit_or_defer_or_inline(task, round);
        }
    }
    
    /**
     * @brief Allocate a DeviceFuture on device heap
     */
    template<typename... ResultTypes>
    __device__ static DeviceFuture<ResultTypes...>* make_future() {
        void* mem = andes::global_malloc(sizeof(DeviceFuture<ResultTypes...>));
        andes_assert(mem != nullptr, "make_future: allocation failed\n");
        memset(mem, 0, sizeof(DeviceFuture<ResultTypes...>));
        auto* f = reinterpret_cast<DeviceFuture<ResultTypes...>*>(mem);
        f->flow_managed = true;
        f->fw_slot = andes::register_framework_alloc(mem);
        return f;
    }

private:
    template<typename TaskType>
    __device__ void submit_or_defer_or_inline(TaskType* task, uint32_t round) {
        __threadfence();
        // Single calling thread → only a block_size==1 first group can run
        // directly here; block>1 groups enqueue normally (they need block_size
        // cooperating threads, which only the host submit kernel provides).
        if constexpr (TaskPathType::first_group_inline_safe &&
                      TaskPathType::first_group_block_size == 1) {
            // Group 0 is a 1-thread BUILD_METADATA + FOR_EACH chain.  Run it inline
            // and let its FOR_EACH handler enqueue Group 1 directly when the task
            // is ready now.  When inputs include unresolved DeviceFutures we still
            // defer — running early would dereference them.
            //
            // The submit / submit_with_future entry points are conventionally
            // called by a single thread (one TaskPath / one future per submit), so
            // we use the no-sync smem_allocator constructor to avoid a block-wide
            // barrier that would deadlock when this code is reached by only one
            // thread of a wider parent task.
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
};

} // namespace andes

// `|` pipelining over flow operators (andes::transform(...) | etc.).
// Included from flow.cuh so users who get the flow class also get the
// pipe overloads without an extra include.
#include <andes/core/pipe.cuh>

#endif // andes_FLOW_CUH
