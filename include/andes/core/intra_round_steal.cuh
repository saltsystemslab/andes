/**
 * @file intra_round_steal.cuh
 * @brief Phase 1 sketch: intra-round work stealing for the bulk-sync executor.
 *
 * RoundStealCursor below is LIVE: process_tasks_kernel_steal in
 * task_executor.cuh uses it, gated behind -DANDES_INTRA_ROUND_STEAL. The
 * steal_task_loop sketch further down documents the original intended shape and
 * is superseded by that kernel. Phase 1 of the work-stealing track (design doc:
 * docs/design/work-stealing-executor.md § "Phased plan"). The LOW-RISK first
 * step: keep the bulk-synchronous round model, reclamation, and termination
 * EXACTLY as today (task_executor.cuh) — only change how tasks within a single
 * round's queue are mapped to CUDA blocks.
 *
 * Today (process_tasks_kernel, task_executor.cuh:62) every block is statically
 * assigned its tasks via `task_id = tid / threads_per_task`. If one task in a
 * round is far heavier than its siblings, the blocks that drew light tasks
 * finish and idle while the heavy block runs — intra-level skew. Phase 1
 * replaces the static mapping with a shared per-queue cursor so finished blocks
 * pull the next unclaimed task index (self-scheduling), and adds a steal hook
 * so a block whose batch is exhausted can claim from the global cursor.
 *
 * This touches NEITHER reclamation (free_queue / defer_free) NOR termination
 * (the controller still tail-launches the next round when any kernel launched).
 * It is fully reversible and testable against the existing correctness suite —
 * results are identical because, per the determinism audit, child slot indices
 * are STRUCTURAL (parent-assigned, derived from logical_tid), not execution
 * order. Reordering which block runs which task index does not change outputs.
 *
 * NOTE: this is a sketch to show the intended shape. The real change lives
 * inside a process_tasks_kernel variant in task_executor.cuh; it is sketched
 * here separately to avoid perturbing the proven kernel until it is GPU-tested.
 */

#ifndef ANDES_INTRA_ROUND_STEAL_CUH
#define ANDES_INTRA_ROUND_STEAL_CUH

#include <cstdint>
#include <cuda_runtime_api.h>

namespace andes {

// Per-queue self-scheduling cursor. One instance per (round, queue_id) launch.
// Lives in global memory; the next free task index is bumped atomically by
// whichever block is ready for more work. Replaces the static
// task_id = tid / threads_per_task assignment.
struct RoundStealCursor {
    unsigned long long next_task = 0;  ///< next unclaimed logical task index
    uint64_t           n_tasks   = 0;  ///< total tasks in this queue this round

    // A block claims a contiguous batch of `batch` task indices to amortize the
    // atomic. Returns the first claimed index, or >= n_tasks when exhausted.
    // TODO(ws-phase1): tune `batch` (1 maximizes balance, >1 cuts atomic
    //   traffic). Could adapt batch by remaining work.
    __device__ uint64_t claim(uint32_t batch) {
        unsigned long long start =
            atomicAdd(&next_task, (unsigned long long)batch);
        return (uint64_t)start;
    }

    __device__ bool exhausted(uint64_t idx) const { return idx >= n_tasks; }
};

// SKETCH of the self-scheduling task loop that would replace the static
// mapping at the top of process_tasks_kernel. The block-collective execution
// (logical_tid / block_id split, task->run) is UNCHANGED from today; only the
// task_id source changes from static division to cursor->claim().
//
// Real integration: process_tasks_kernel gains a `RoundStealCursor* cursor`
// param; executor_main_kernel allocates one per launched queue (reused from a
// small pool to avoid per-round malloc). The existing oversized-task /
// single-task / CDP2 paths are untouched — Phase 1 only affects the
// many-small-tasks path.
//
// template <typename Executor>
// __device__ void steal_task_loop(Executor* executor, uint32_t round,
//                                  uint32_t queue_id, uint64_t threads_per_task,
//                                  RoundStealCursor* cursor, smem_allocator alloc) {
//     constexpr uint32_t kBatch = 1;  // TODO(ws-phase1): tune
//     // One block draws batches until the queue is drained; threads within the
//     // block cooperate per task exactly as process_tasks_kernel does today.
//     for (;;) {
//         uint64_t base = (threadIdx.x == 0) ? cursor->claim(kBatch) : 0;
//         // broadcast base across the block via smem / __shfl_sync ...
//         if (cursor->exhausted(base)) break;
//         for (uint32_t b = 0; b < kBatch; ++b) {
//             uint64_t task_id = base + b;
//             if (cursor->exhausted(task_id)) break;
//             auto task = executor->get_task(round, queue_id, task_id);
//             // ... existing logical_tid / block_id split + task->run(...) ...
//         }
//     }
// }
//
// TODO(ws-phase1): once GPU-verified, fold this into task_executor.cuh as the
//   default many-small-tasks path behind a -DANDES_INTRA_ROUND_STEAL flag, then
//   benchmark on a skewed for_each workload vs the static mapping.

}  // namespace andes

#endif  // ANDES_INTRA_ROUND_STEAL_CUH
