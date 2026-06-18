/**
 * @file work_stealing_executor.cuh
 * @brief Skeleton of the persistent-megakernel work-stealing executor backend.
 *
 * Phase 2 target of the work-stealing track. SKELETON ONLY — this is a faithful
 * structural sketch that compiles plausibly and models the SAME public surface
 * the ExecutorBackend seam defines (see docs/design/executor-backend-seam.md).
 * The scheduling internals (deque ops, megakernel loop, termination, epoch
 * reclamation) are stubs with detailed TODOs pointing at the design doc
 * (docs/design/work-stealing-executor.md). It is NOT functional yet.
 *
 * Design references:
 *   docs/design/work-stealing-executor.md — full design (topology, Chase-Lev
 *     deque, termination protocol, epoch-based reclamation, oversized tasks,
 *     determinism audit, occupancy risk, phased plan).
 *   docs/design/executor-backend-seam.md — the front-end surface this must
 *     satisfy so it drops in behind flow<ExecutorType, ...>.
 *
 * Mapping from the bulk-sync executor (task_executor.cuh) this replaces:
 *   - queues[3] round rotation        -> per-worker Chase-Lev deques + EBR
 *   - executor_main_kernel <<<1,128>>> -> ws_megakernel <<<R, ExecutorBlockSize>>>
 *   - holder_queue (defer)            -> global pending/re-try structure
 *   - free_queue + drain_free_queue   -> per-worker epoch retire lists
 *   - submit(task, round)             -> submit(task, epoch_token) [token ignored]
 */

#ifndef ANDES_WORK_STEALING_EXECUTOR_CUH
#define ANDES_WORK_STEALING_EXECUTOR_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>

#include <andes/core/task_base.cuh>
#include <andes/core/executor_backend.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/utils/andes_assert.cuh>
#include <gpu_error/transfer.cuh>
#include <gpu_error/helpers.cuh>

#ifndef EXECUTOR_SMEM_SIZE_DEFAULT
#define EXECUTOR_SMEM_SIZE_DEFAULT 8192
#endif

namespace andes {

// Sentinel local-epoch value meaning "this worker is not inside any task"
// (idle/stealing). Used by the reclamation pass to compute the safe epoch as
// the min over ACTIVE workers only.
static constexpr uint64_t WS_EPOCH_INACTIVE = ~0ull;

// ---------------------------------------------------------------------------
// Chase-Lev work-stealing deque (one per worker).
//
// Holds the SAME GpuTaskBase* pointers the bulk-sync queues hold. Owner pushes
// /pops the bottom (LIFO); thieves steal from the top (FIFO). LEADER-ONLY: only
// threadIdx.x == 0 of a worker block touches top/bottom/buf; the popped task is
// broadcast to the rest of the block via shared memory by the megakernel loop.
//
// SKELETON: the bodies are non-functional placeholders. The real
// implementation needs the classic Chase-Lev memory-ordering dance adapted to
// the CUDA memory model (release on bottom store, acquire+CAS on top, the
// single-element pop_bottom reread-top + CAS). See design doc § "Per-worker
// Chase-Lev deque".
// ---------------------------------------------------------------------------
template <typename Task = GpuTaskBase*>
struct ChaseLevDeque {
    Task*               buf      = nullptr;  ///< circular backing store
    uint64_t            capacity = 0;        ///< must be a power of two
    unsigned long long  top      = 0;        ///< stolen-from end (thieves)
    unsigned long long  bottom   = 0;        ///< owner end (push/pop)

    // Owner: push a freshly-spawned child task onto the bottom (LIFO).
    // TODO(ws-phase2): release-store bottom after writing buf[bottom & mask].
    //   On overflow (bottom - top == capacity) spill to the global fallback
    //   queue rather than dropping the task (design doc § deque / fallback).
    __device__ bool push_bottom(Task /*t*/) {
        // TODO: implement. Returns false on overflow (caller spills).
        return false;
    }

    // Owner: pop the most recent task from the bottom (LIFO).
    // TODO(ws-phase2): decrement bottom, __threadfence(), reread top; on the
    //   single-element case CAS top to resolve the owner-vs-thief race; restore
    //   bottom if we lost. Returns nullptr when empty.
    __device__ Task pop_bottom() {
        // TODO: implement.
        return nullptr;
    }

    // Thief: steal the oldest task from the top (FIFO).
    // TODO(ws-phase2): acquire-load top, load bottom; if top >= bottom empty;
    //   read buf[top & mask], CAS top -> top+1; on CAS failure return nullptr
    //   (lost the race, treat as empty for this attempt).
    __device__ Task steal_top() {
        // TODO: implement.
        return nullptr;
    }

    __device__ bool empty() const { return bottom <= top; }
};

// ---------------------------------------------------------------------------
// Per-worker epoch-based-reclamation retire list (sharded; one per worker).
//
// Replaces the bulk-sync free_queue + 4-bit rounds_remaining counter. A
// defer_free'd pointer is stamped with retire_epoch = global_epoch + grace and
// pushed here; freed only once every ACTIVE worker's local_epoch has advanced
// past retire_epoch. SKELETON: storage + ops are stubs.
// ---------------------------------------------------------------------------
struct EpochRetireList {
    struct Retired { void* ptr; uint64_t retire_epoch; };
    Retired*           buf      = nullptr;
    uint64_t           capacity = 0;
    unsigned long long head     = 0;

    // TODO(ws-phase2): append (ptr, retire_epoch). On overflow, force a
    //   reclamation pass (or spill). See design doc § "Memory reclamation".
    __device__ void retire(void* /*ptr*/, uint64_t /*retire_epoch*/) {
        // TODO: implement.
    }

    // TODO(ws-phase2): free every entry with retire_epoch < safe_epoch.
    __device__ void reclaim(uint64_t /*safe_epoch*/) {
        // TODO: implement.
    }
};

// ---------------------------------------------------------------------------
// WorkStealingExecutor — persistent-megakernel work-stealing backend.
//
// Models the same device-side surface as Executor (submit / defer / defer_free)
// and the same host launch_tasks(), so it satisfies ExecutorBackend and drops
// in behind flow<WorkStealingExecutor<>, ...>. The `epoch_token` argument to
// submit() is accepted for ABI compatibility with the front-end but its VALUE
// is ignored (there are no rounds) — see seam doc § "Hiding round".
// ---------------------------------------------------------------------------
template <typename Task = GpuTaskBase*, uint32_t executorBlockSize = 256>
class WorkStealingExecutor {
public:
    using my_type   = WorkStealingExecutor<Task, executorBlockSize>;
    using TaskType  = Task;  ///< matches Executor::TaskType (seam requirement)

    static constexpr uint32_t ExecutorBlockSize = executorBlockSize;
    static_assert(executorBlockSize <= 256,
        "ExecutorBlockSize must be <= 256 (matches BulkSyncExecutor; bounds "
        ".block<N>()).");
    static_assert(sizeof(Task) == 8, "Bad task size");

    // --- topology / scheduling state (see design doc § Topology) ---
    uint32_t            num_sms          = 0;   ///< probed at construction
    uint32_t            resident_blocks  = 0;   ///< R ~= 2 * num_sms (worker count)
    uint32_t            smem_bytes       = EXECUTOR_SMEM_SIZE_DEFAULT;

    ChaseLevDeque<Task>* deques          = nullptr;  ///< [resident_blocks]
    EpochRetireList*     retire_lists    = nullptr;  ///< [resident_blocks]

    // Global fallback MPMC queue for deque overflow + the host seed task.
    // TODO(ws-phase2): a single lock-free MPMC ring (or reuse MultiQueue).
    Task*               fallback_buf     = nullptr;
    uint64_t            fallback_capacity = 0;
    unsigned long long  fallback_head    = 0;
    unsigned long long  fallback_tail    = 0;

    // --- termination detection (see design doc § Termination) ---
    // increment-BEFORE-publish; decrement AFTER a task's children are published.
    unsigned long long  outstanding_tasks = 0;
    int                 idle_workers       = 0;

    // --- epoch-based reclamation (see design doc § Reclamation) ---
    unsigned long long  global_epoch      = 0;
    unsigned long long* local_epoch        = nullptr;  ///< [resident_blocks], WS_EPOCH_INACTIVE when idle

    // =====================================================================
    // Device-side front-end surface (the ExecutorBackend contract).
    // =====================================================================

    /// Make `t` runnable. `epoch_token` is ignored (no rounds) — accepted only
    /// to match the front-end's submit(task, round) call shape so operation
    /// run() bodies need no edits. Pushes onto the calling worker's deque
    /// bottom; spills to the fallback queue on overflow.
    /// TODO(ws-phase2): increment outstanding_tasks BEFORE publishing (the
    ///   parent does the +N atomicAdd before its pushes — see termination
    ///   protocol). Identify the calling worker_id (blockIdx.x of the
    ///   megakernel) and push to deques[worker_id].
    __device__ void submit(Task /*t*/, uint32_t /*epoch_token*/) {
        // TODO: deques[worker_id].push_bottom(t) or fallback enqueue.
    }

    /// Task not ready (unresolved future input). Re-attempted later; counts as
    /// outstanding until resolved or cancelled (deadlock-breaker: cancel the
    /// whole pending set if a full pass makes zero progress — design doc).
    /// TODO(ws-phase2): enqueue onto the global pending/re-try structure.
    __device__ void defer(Task /*t*/) {
        // TODO: implement.
    }

    /// Retire `p` for reclamation after `grace` epochs. Replaces the bulk-sync
    /// round-keyed free queue. `grace` maps the old `rounds_remaining` directly
    /// to an epoch delta ("free no earlier than `grace` epochs from now").
    /// TODO(ws-phase2): retire_lists[worker_id].retire(p, global_epoch + grace).
    ///   The 16-byte-alignment trick is dropped (epoch stored explicitly); keep
    ///   the alignment assert only as a cheap sanity check.
    __device__ void defer_free(void* /*p*/, uint32_t /*grace*/ = 0) {
        // TODO: implement.
    }

    // =====================================================================
    // Host-side lifecycle (NOT part of ExecutorBackend — backend-specific).
    // =====================================================================

    struct Builder {
        uint32_t resident_blocks_  = 0;     ///< 0 => auto (2 * num_sms)
        uint64_t deque_capacity_   = 4096;  ///< per-worker, power of two
        uint64_t fallback_capacity_= 1u << 20;
        uint32_t smem_bytes_       = EXECUTOR_SMEM_SIZE_DEFAULT;

        __host__ Builder& resident_blocks(uint32_t n) { resident_blocks_ = n; return *this; }
        __host__ Builder& deque_capacity(uint64_t n)  { deque_capacity_ = n; return *this; }
        __host__ Builder& fallback_capacity(uint64_t n){ fallback_capacity_ = n; return *this; }
        __host__ Builder& smem_bytes(uint32_t n)       { smem_bytes_ = n; return *this; }

        __host__ my_type* build() {
            return my_type::generate_on_device(
                resident_blocks_, deque_capacity_, fallback_capacity_, smem_bytes_);
        }
    };

    __host__ static Builder builder() { return Builder{}; }

    // TODO(ws-phase2): allocate deques/retire_lists/fallback/local_epoch on
    //   device, probe num_sms, default resident_blocks to 2*num_sms capped by
    //   the megakernel's measured occupancy, move_to_device, register for atexit.
    __host__ static my_type* generate_on_device(uint32_t /*resident_blocks*/,
                                                 uint64_t /*deque_capacity*/,
                                                 uint64_t /*fallback_capacity*/,
                                                 uint32_t /*smem_bytes*/ = EXECUTOR_SMEM_SIZE_DEFAULT) {
        // TODO: implement. Skeleton returns nullptr.
        return nullptr;
    }

    // TODO(ws-phase2): free all device allocations.
    __host__ static void free_on_device(my_type* /*device_version*/) {
        // TODO: implement.
    }

    /// Host entry: launch the persistent megakernel and block until all work
    /// drains. Same signature as Executor::launch_tasks() (seam requirement).
    /// TODO(ws-phase2): launch ws_megakernel<<<resident_blocks, ExecutorBlockSize,
    ///   smem_bytes>>>(this); cudaDeviceSynchronize(); finalize_all() handles.
    __host__ void launch_tasks() {
        // TODO: implement.
    }

    // =====================================================================
    // Internal device helpers used by the megakernel (stubs).
    // =====================================================================

    /// Try to find work: own deque bottom first (LIFO), then steal from a
    /// random victim's top (FIFO). Returns nullptr if none found this attempt.
    /// TODO(ws-phase2): random victim selection + bounded steal sweep.
    __device__ Task find_work(uint32_t /*worker_id*/) {
        // TODO: implement.
        return nullptr;
    }

    /// Has the whole flow terminated? See design doc § Termination — the
    /// authority is outstanding_tasks == 0 (decremented strictly after children
    /// are published), gated by idle_workers == resident_blocks. A worker
    /// announcing idle must re-read outstanding AFTER the announce to avoid the
    /// declare-too-early race.
    /// TODO(ws-phase2): implement the increment-before-publish protocol.
    __device__ bool termination_reached() {
        // TODO: implement.
        return true;  // skeleton: pretend done so a stray launch can't hang.
    }

    /// Reclamation pass: compute safe_epoch = min over active workers of
    /// local_epoch, then drain every worker's retire list below it.
    /// TODO(ws-phase2): implement.
    __device__ void try_reclaim() {
        // TODO: implement.
    }
};

// Backward-compatible alias parallel to BulkSyncExecutor, so call sites can be
// templated on a descriptive name.
template <typename Task = GpuTaskBase*, uint32_t executorBlockSize = 256>
using WSExecutor = WorkStealingExecutor<Task, executorBlockSize>;

// Pin the skeleton to the seam: it must satisfy ExecutorBackend even while the
// internals are stubs (the surface is what the front-end binds to). If this
// fails, the skeleton has drifted from the contract.
static_assert(ExecutorBackend<WorkStealingExecutor<>>,
    "WorkStealingExecutor<> must satisfy the ExecutorBackend concept — it is "
    "the surface flow<WorkStealingExecutor<>, ...> binds to. See "
    "docs/design/executor-backend-seam.md.");

// ---------------------------------------------------------------------------
// Persistent work-stealing megakernel (Phase 2 entry point) — SKELETON.
//
// One CUDA block == one logical worker (block-collective task execution,
// matching process_tasks_kernel's logical_tid/block_id mapping). The leader
// (threadIdx.x == 0) drives the deque and broadcasts the popped task via smem;
// the whole block then cooperates to run it. See design doc § Topology for the
// pseudocode this expands.
// ---------------------------------------------------------------------------
template <typename Executor>
__global__ void ws_megakernel(Executor* /*ws*/) {
    // extern __shared__ uint32_t smem[];
    // __shared__ typename Executor::TaskType s_task;
    // __shared__ int s_have_work;
    // uint32_t worker_id = blockIdx.x;
    //
    // for (;;) {
    //   if (threadIdx.x == 0) {
    //     auto t = ws->find_work(worker_id);
    //     s_task = t; s_have_work = (t != nullptr);
    //   }
    //   __syncthreads();
    //   if (s_have_work) {
    //     // publish local_epoch = global_epoch (enter critical section)
    //     // run block-collective: grid-stride over logical_tid if the task
    //     //   needs more threads than this block has (oversized-task option 1);
    //     //   spill huge tasks to a CDP2 child launch (option 2).
    //     // s_task->run(allocator, /*epoch_token=*/0, logical_tid, block_id);
    //     // decrement outstanding_tasks AFTER children published.
    //     // local_epoch = WS_EPOCH_INACTIVE; ws->try_reclaim();
    //   } else {
    //     if (ws->termination_reached()) break;
    //     // backoff(); then retry steal.
    //   }
    //   __syncthreads();
    // }
    //
    // TODO(ws-phase2): implement the loop above.
}

}  // namespace andes

#endif  // ANDES_WORK_STEALING_EXECUTOR_CUH
