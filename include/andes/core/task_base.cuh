// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file task_base.cuh
 * @brief Base class for all GPU tasks with dynamic dispatch support
 * 
 * Defines the interface that all tasks must implement for execution in the
 * andes task system. Provides virtual methods for runtime polymorphism.
 */

#ifndef andes_TASK_BASE_CUH
#define andes_TASK_BASE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
// gpu_error/log.cuh is NOT included: Andes never uses the device log, and its
// non-template host helpers instantiate ~12k PTX lines of log-vector kernels
// in every translation unit. Include only what Andes uses from that chain.
#include <gallatin/allocators/alloc_utils.cuh>
#include <gallatin/allocators/global_allocator.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <string>
#include <andes/utils/smem_allocator.cuh>

// ── Optimization ablation switches (paper ablation study) ────────────────────
// Both default ON; with the defaults the generated code is unchanged. Build with
// -DANDES_DEVIRT=0 and/or -DANDES_FAST_REDUCE=0 to measure each optimization.
//
// ANDES_DEVIRT       devirtualized dispatch: tasks expose a static run_direct
//                    trampoline that the executor calls from a kernel specialised
//                    on it (process_single_task_kernel), and CLOSE-ending chains
//                    run through the vtable-free typed_run_kernel. 0 = every task
//                    executes through the virtual GpuTaskBase::run() path.
// ANDES_FAST_REDUCE  fused typed reduce: a chain ending in a fast-path REDUCE runs
//                    as one typed_reduce_kernel (upstream TRANSFORM/FILTERs fused,
//                    register -> warp -> block tree, one commit per block). 0 =
//                    the reduce runs the generic per-task holder path (per-task
//                    commit into the reducer).
// ANDES_FUSION       operator fusion: adjacent fusable operators (transform/filter
//                    with matching block sizes, plus a matching terminator such as
//                    reduce/close) form ONE holder group = one task / kernel.
//                    0 = no operator is fusable, so every operator is its own task.
#ifndef ANDES_DEVIRT
#define ANDES_DEVIRT 1
#endif
#ifndef ANDES_FAST_REDUCE
#define ANDES_FAST_REDUCE 1
#endif
#ifndef ANDES_FUSION
#define ANDES_FUSION 1
#endif
// Round-hop removal for chains of typed stages (see task.cuh):
//   ANDES_CLOSE_DIRECT_SUBMIT — a typed CLOSE's continuation whose readiness is
//     already decided (no reducer, every input resolved, none skipped) is
//     submitted straight to the next round instead of parking in the holder
//     queue for an extra drain round. Exactly the decision the drain would make.
//   ANDES_INLINE_SPAWN_LAUNCH — a FOR_EACH whose spawned child is a typed
//     (fast_reduce) task launches that child's kernel in the current round,
//     exactly as the controller's one-task path would one round later.
//     Bounded by ANDES_INLINE_SPAWN_BUDGET launches per round.
#ifndef ANDES_CLOSE_DIRECT_SUBMIT
#define ANDES_CLOSE_DIRECT_SUBMIT 1
#endif
//   ANDES_CLOSE_ELIDE_TAIL — when a typed CLOSE (or SCAN..CLOSE) group is followed
//     only by the flow's terminal CLOSE_PASSTHROUGH group (which just frees the
//     close metadata) and nothing observes the result (no future, parent reducer,
//     carry, or future-typed output, no subflow in the path), the launching task
//     frees the metadata itself and skips that continuation round.
#ifndef ANDES_CLOSE_ELIDE_TAIL
#define ANDES_CLOSE_ELIDE_TAIL 1
#endif
#ifndef ANDES_INLINE_SPAWN_LAUNCH
#define ANDES_INLINE_SPAWN_LAUNCH 1
#endif
//   ANDES_CLOSE_ELIDE_META — build no CloseMetadata for a close whose group is
//     statically filter-free (for_each -> [transform ->] close) when one task
//     spawns it: logical task 0 is then the only possible winner, so the
//     metadata's winner flag is redundant (saves a malloc + free per stage).
#ifndef ANDES_CLOSE_ELIDE_META
#define ANDES_CLOSE_ELIDE_META 1
#endif
//   ANDES_STAGE_CHAIN — a typed close stage whose continuation group is statically
//     simple runs that continuation in a tail-launched one-thread kernel instead of
//     a heap task submitted to the next executor round (see andes_chain_slot).
#ifndef ANDES_STAGE_CHAIN
#define ANDES_STAGE_CHAIN 1
#endif
//   ANDES_REDUCE_CHAIN — a typed REDUCE whose reducer has exactly one contributor
//     launch (single-FOR_EACH flow of plain ops, see FlowTask::reduce_tail_chainable)
//     tail-launches its EXTRACT_REDUCER_RESULT continuation instead of parking it
//     for a holder-queue drain round; from a run-mode seed no controller starts.
#ifndef ANDES_REDUCE_CHAIN
#define ANDES_REDUCE_CHAIN 1
#endif
// Continuation tasks up to this size live in a TaskPath chain slot (no malloc).
#ifndef ANDES_CHAIN_SLOT_BYTES
#define ANDES_CHAIN_SLOT_BYTES 512
#endif
#ifndef ANDES_INLINE_SPAWN_BUDGET
#define ANDES_INLINE_SPAWN_BUDGET 32
#endif
//   ANDES_INLINE_CLEAN_MAX — the controller frees a drained queue of at most
//     this many tasks itself (free each task, then reset the pool blocks — the
//     same order clean_tasks_kernel -> reset_blocks_kernel enforce with a kernel
//     boundary) instead of launching that two-kernel chain, which otherwise sits
//     on every small round's critical path. 0 disables.
//   ANDES_ELIDE_FINAL_ROUND — when a round's only task is a typed task whose kernel
//     the controller launched itself and nothing else is queued, deferred or
//     pending free, the controller frees that task and ends the run instead of
//     tail-launching a round whose only job is to find the queues empty.
//   ANDES_PDL — on sm_90+, launch_tasks() launches the round-0 controller with
//     programmatic dependent launch so it overlaps the preceding submit kernel
//     (which triggers dependents at its start); round 0 waits on
//     griddepcontrol.wait before touching executor state.
#ifndef ANDES_PDL
#define ANDES_PDL 1
#endif
#ifndef ANDES_ELIDE_FINAL_ROUND
#define ANDES_ELIDE_FINAL_ROUND 1
#endif
// -DANDES_CTRL_TRACE: globaltimer stamps at fixed points of the seed kernel and the
// round-0 controller (andes::andes_ctrl_trace[i]), for start-cost tuning only.
// -DANDES_KOCC: max simultaneously resident blocks per SM of each device-launched kernel
// family (andes_kocc_max[kind][smid]) -- the occupancy CDP grids REALLY get, which the
// host occupancy API cannot report. Thread 0 of each block counts in/out (RAII).
#ifdef ANDES_KOCC
namespace andes {
static __device__ unsigned int andes_kocc_cur[16][512], andes_kocc_max[16][512];
struct KoccScope {
    unsigned int k, s;
    __device__ explicit KoccScope(unsigned int kind) : k(kind) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); s &= 511u;
        if (threadIdx.x == 0) atomicMax(&andes_kocc_max[k][s], atomicAdd(&andes_kocc_cur[k][s], 1u) + 1u);
    }
    __device__ ~KoccScope() { if (threadIdx.x == 0) atomicSub(&andes_kocc_cur[k][s], 1u); }
};
}
#define ANDES_KOCC(kind) ::andes::KoccScope _andes_kocc_scope(kind)
#else
#define ANDES_KOCC(kind) ((void)0)
#endif
// -DANDES_LAZY_DEBUG: event ring in host-mapped memory (readable while kernels hang).
#ifdef ANDES_LAZY_DEBUG
namespace andes { static __device__ unsigned long long* andes_dbg_ring = nullptr; static __device__ unsigned int andes_dbg_n = 0; }
#define ANDES_DBG_EV(code, val) do { unsigned long long* _r = ::andes::andes_dbg_ring; if (_r) { const unsigned int _i = atomicAdd(&::andes::andes_dbg_n, 1u); \
    if (_i < 4096u) *(volatile unsigned long long*)&_r[_i] = ((unsigned long long)(code) << 56) | ((unsigned long long)(val) & 0x00ffffffffffffffull); __threadfence_system(); } } while (0)
#else
#define ANDES_DBG_EV(code, val) ((void)0)
#endif
#ifdef ANDES_CTRL_TRACE
namespace andes { static __device__ unsigned long long andes_ctrl_trace[32]; }
#define ANDES_CTRL_STAMP(i) do { unsigned long long _ct; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_ct)); ::andes::andes_ctrl_trace[(i)] = _ct; } while (0)
#else
#define ANDES_CTRL_STAMP(i) ((void)0)
#endif
#ifndef ANDES_INLINE_CLEAN_MAX
#define ANDES_INLINE_CLEAN_MAX 1
#endif
// ANDES_REDUCE_USE_TREE — how typed_reduce_kernel combines partials:
//   0 = one commit per logical task (same-address atomic per element)
//   1 = warp shuffle + smem stage + __syncthreads, one commit per block
//   2 = warp shuffle, one commit per warp (no block barrier)
//   3 = warp shuffle, warps fold into a per-block smem accumulator with the
//       reducer's own commit, the LAST warp (ticket) commits globally: one
//       global commit per block and no warp waits for a slower one (default;
//       d4067: flat 16M reduce 7.3 -> 0.21 ms, skewed tricount unchanged,
//       where mode 1 cost +5%).
//   Defined HERE, not in task_executor.cuh: task.cuh tests it with #if before
//   task_executor.cuh is preprocessed (andes.cuh includes flow.cuh first), so a
//   default there silently evaluated as 0 and every typed reduce did one
//   same-address atomic per element.
#ifndef ANDES_REDUCE_USE_TREE
#define ANDES_REDUCE_USE_TREE 3
#endif
// Executor dispatch gate: may this task be launched as its own specialised kernel
// (typed fast kernel or devirtualized run_direct kernel)? With ANDES_DEVIRT=0 only
// the typed reduce kernel (governed by ANDES_FAST_REDUCE) keeps that path.
#if ANDES_DEVIRT
#define ANDES_TASK_DIRECT_DISPATCH(task) ((task)->run_direct != nullptr)
#else
#define ANDES_TASK_DIRECT_DISPATCH(task) ((task)->fast_reduce)
#endif

namespace andes {

// Forward declaration
struct ReducerMetadataBase;

// Header at the base of a spawn-bundle arena (Lever C — automatic spawn
// bundling). When a recurse body spawns K children, they are carved from one
// arena instead of K separate global_malloc calls; each child's
// GpuTaskBase::bundle_head points here and `refcount` is set to the number of
// siblings carved into the arena. The cleanup/drain free path decrements
// refcount per sibling and the LAST one to be cleaned frees the whole arena
// exactly once — no double-free (K frees of one block) and no use-after-free
// (carving all completes in the spawn round, strictly before any cleanup
// decrement a round later, so refcount is stable before the first decrement).
// 16-byte aligned so tasks carved after it stay 16-byte aligned.
struct alignas(16) BundleArenaHeader {
    unsigned int refcount;
};

/**
 * @brief Base class for all GPU tasks with dynamic dispatch
 * 
 * GpuTaskBase provides the interface that all tasks must implement. It supports
 * dynamic dispatch through virtual methods, thread mapping, and metadata management.
 * All concrete task types must inherit from this class.
 */
struct GpuTaskBase {

  uint32_t n_threads_in_task;  ///< Number of threads per task instance
  void* future_ptr;            ///< Pointer to future for result (propagated to child tasks)
  uint32_t block_size;         ///< Number of blocks for this task
  ReducerMetadataBase* reducer_ptr;  ///< Pointer to reducer (if this task has a REDUCE/AGGREGATE operation)
  ReducerMetadataBase* parent_reducer_ptr;  ///< Parent's reducer to decrement when this task completes
  void* carry_ptr;             ///< Pointer to carried data (separate from reducer)
  bool is_first;               ///< True if the spawning thread was the designated "first"
  bool fast_reduce = false;    ///< True if this task supports fast-path reduce kernel
  /// True when this FlowTask was placement-new'd into a larger combined
  /// allocation (currently: embedded in an AggNode block at the Phase 3
  /// FOR_EACH spawn site). The framework's per-task `global_free(task)` is
  /// a no-op for embedded tasks; the host AggNode's free path reclaims the
  /// whole block.
  bool is_embedded = false;
  /// Per-round inline-launch budget slots (Executor::try_take_inline_launch) this
  /// task's launch holds: 1 when an inline for_each spawn launched it; for an
  /// ANDES_STAGE_CHAIN continuation, its own link's slot plus the slot of the typed
  /// stage before it. The continuation returns them when it starts (both kernels
  /// have finished by then), so a chain inside one round never exhausts the budget
  /// -- and the budget still bounds how many links are in flight at once.
  uint8_t inline_slots_held = 0;

  /// Non-null when this task was carved from a shared spawn-bundle arena
  /// (Lever C). Points at the arena's BundleArenaHeader. The free path
  /// decrements the header's refcount and the last sibling frees the arena;
  /// individual `global_free(task)` is skipped (the task lives inside the
  /// arena). nullptr => stock per-task allocation, freed individually.
  void* bundle_head = nullptr;

  /// Hyperreducer view this task writes its body value into. Type-erased
  /// (DetView<T>*) so non-templated GpuTaskBase can carry it. nullptr when
  /// the flow doesn't use deterministic_reduce.
  void*    det_view_array = nullptr;
  /// Body slot index in det_view_array->slots(). The subtree slot is at
  /// (det_view_slot_idx + 1); per-body ctx.subtask contributions land in a
  /// SubtreeChain whose final fold writes into that subtree slot.
  uint64_t det_view_slot_idx = 0;
  /// Number of ctx.subtask calls the body made. Combined with det_subtask_chain
  /// (a SubtreeChain<T>* allocated lazily on the first call), this lets the
  /// DETERMINISTIC_REDUCE op tell "no subtasks → claim body + subtree slot in
  /// one shot" from "has subtasks → claim body slot only; chain merge will
  /// fill the subtree slot once all subtask folds land".
  uint32_t det_subtask_count = 0;
  /// SubtreeChain<T>* allocated lazily by the first ctx.subtask call inside
  /// the body. Type-erased so non-templated GpuTaskBase can carry it.
  void*    det_subtask_chain = nullptr;

  /// DetAggregateView<T>* — parallels det_view_array but for the
  /// deterministic_aggregate operator. Type-erased; nullptr when the flow
  /// doesn't use deterministic_aggregate. Kept separate from det_view_array
  /// so a single flow could in principle use both side-by-side (not exercised
  /// in Phase 1 but the field placement makes that extension free).
  void*    det_aggregate_view = nullptr;

  /// Function pointer type for devirtualized run calls
  using run_fn_t = bool (*)(GpuTaskBase*, smem_allocator, uint32_t, uint64_t, uint32_t);

  /// Direct (non-virtual) run function pointer, set at construction by concrete task types
  run_fn_t run_direct;

  /**
   * @brief Construct a new GpuTaskBase
   *
   * @param n_threads Number of threads per task instance
   * @param blocks Number of blocks for parallel execution
   */
  __host__ __device__ GpuTaskBase(uint32_t n_threads = 1, uint32_t blocks = 1)
    : n_threads_in_task(n_threads), future_ptr(nullptr), block_size(blocks), reducer_ptr(nullptr), parent_reducer_ptr(nullptr), carry_ptr(nullptr), is_first(false), fast_reduce(false), run_direct(nullptr) {}

  /**
   * @brief Execute one round of the task
   * 
   * @param round Current execution round
   * @param tid Thread ID within the task
   * @param block_id Block ID for parallel execution
   * @return true if task should continue, false if complete
   */
  virtual __device__ bool run(smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) = 0;
  
  /**
   * @brief Launch a custom typed kernel via CDP. Override in FlowTask for fast-reduce.
   */
  virtual __device__ void launch_custom_kernel(void* executor, uint32_t round, uint64_t n_logical_tasks, uint32_t n_blocks, uint32_t smem_bytes) {}

  /**
   * @brief Destroy the task and free resources
   */
  virtual __device__ void destroy() = 0;
  
  /**
   * @brief Check if all dependencies are satisfied
   *
   * Returns true once every input future is "resolved" — either holding a
   * real result (set() was called) or marked was_skipped (set_skipped() was
   * called, or the kernel left it unwritten and the host finalize ran).
   * Skipped inputs count as resolved here so dependents stop blocking; the
   * holder-queue drain decides at submit-time whether to actually execute
   * the task or cancel its chain.
   *
   * @return true if task is ready for the drain to make a decision on,
   *         false otherwise
   */
  virtual __device__ bool ready() const = 0;

  /**
   * @brief Returns true if any input future of this task is was_skipped.
   *
   * Used by drain_holder_queue (and the close_holder_queue safety net) to
   * differentiate "task is ready to execute" from "task should be cancelled
   * because an upstream chain was skipped". Default false for task types
   * that don't take DeviceFuture inputs (FOR_EACH children, recurse subtasks,
   * etc.).
   */
  virtual __device__ bool any_input_skipped() const { return false; }

  /**
   * @brief Cancel this task's chain when its upstream was skipped.
   *
   * Called by the holder-queue drain (when any_input_skipped() returns true)
   * or by the close_holder_queue safety net. Mirrors the end-of-chain
   * bookkeeping that FlowTask::run() would have done with filter_passed=false:
   *   - if this task is end-of-chain (TaskIndex+1 >= task_count), propagate
   *     skip to future_ptr (chains the skip downstream),
   *   - decrement parent_reducer_ptr's pending_defers to balance any
   *     increment a parent SUBFLOW/WHILE_BODY/DEVICE_SUBFLOW handler did
   *     when it spawned this chain.
   *
   * Does NOT free `this` — the caller is responsible for global_free after
   * this returns. Default no-op for task types that don't participate in
   * the FlowTask end-of-chain protocol.
   */
  virtual __device__ void cancel_chain() {}
  
  /**
   * @brief Get total number of threads across all blocks
   * 
   * @return Total thread count
   */
  virtual __device__ uint64_t get_total_threads() const { return n_threads_in_task * block_size; }
  
  /**
   * @brief Map internal thread ID to logical thread ID
   * 
   * @param internal_tid Internal thread identifier
   * @return Logical thread ID
   */
  virtual __device__ uint64_t map_to_logical_tid(uint64_t internal_tid) const { 
    return (block_size == 1) ? internal_tid : (internal_tid / block_size); 
  }
  
  /**
   * @brief Map internal thread ID to block ID
   * 
   * @param internal_tid Internal thread identifier
   * @return Block ID
   */
  virtual __device__ uint64_t map_to_block_id(uint64_t internal_tid) const { 
    return (block_size == 1) ? 0 : (internal_tid % block_size); 
  }
  

};

} // namespace andes

#endif // andes_TASK_CUH
