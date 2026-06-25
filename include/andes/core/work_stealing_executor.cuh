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
#include <cstdlib>   // getenv/atol — ANDES_WS_STACK_KB perf override in launch_tasks

#include <andes/core/task_base.cuh>
#include <andes/core/executor_backend.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/submission_handle.cuh>
#include <gpu_error/transfer.cuh>
#include <gpu_error/helpers.cuh>
#include <cooperative_groups.h>

#ifndef EXECUTOR_SMEM_SIZE_DEFAULT
#define EXECUTOR_SMEM_SIZE_DEFAULT 8192
#endif

// Width (in threads) of one logical work-stealing worker inside a physical
// block. The persistent megakernel partitions each CUDA block of
// ExecutorBlockSize threads into ExecutorBlockSize / WS_WORKER_WIDTH INDEPENDENT
// workers, each of which pops + runs its own task. Default 32 (one warp): the
// only intra-worker collective a task body can need is then warp-scoped
// (__syncwarp / __shfl_sync), which is independent per warp — so the megakernel
// uses NO __syncthreads() at all and workers in the same block run different
// tasks concurrently and reform on their own schedule. Must be a power of two,
// <= warpSize (32), and divide ExecutorBlockSize evenly.
#ifndef WS_WORKER_WIDTH
#define WS_WORKER_WIDTH 32
#endif

namespace andes {

// Sentinel local-epoch value meaning "this worker is not inside any task"
// (idle/stealing). Used by the reclamation pass to compute the safe epoch as
// the min over ACTIVE workers only.
static constexpr uint64_t WS_EPOCH_INACTIVE = ~0ull;

// Forward declaration: WorkStealingExecutor::generate_on_device references
// ws_megakernel<my_type> for the occupancy probe, but the kernel is defined
// after the class (it needs the complete Executor type). Declare it here so the
// member-template body finds the name.
template <typename Executor>
__global__ void ws_megakernel(Executor* ws);

// Drains the executor's deferred-free queue: grid-strides [head, tail) and
// global_free()s every pointer. Launched after the megakernel returns (the WS
// region's end boundary), so all defer_free'd scratch is reclaimed in bulk.
template <typename Executor>
__global__ void ws_free_drain_kernel(Executor* ws);

// ---------------------------------------------------------------------------
// Wide-for_each PIECEMEAL DEQUEUE (peek-head model).
//
// A wide for_each child (block_size==1, n_threads_in_task = N > WS_WIDE_THRESHOLD)
// is ONE queue entry holding a logical range [0,N) with a shared chunk cursor.
// Consumers PEEK the entry at the ring head (without advancing head), atomicAdd a
// CHUNK off `next_chunk`, run that chunk grid-strided across the block's threads,
// and LEAVE the entry. Head advances past it only when a claimer observes the
// cursor exhausted. Retire-once = the unique finisher whose atomicAdd(&ran,g)
// makes `ran == n`. Many blocks peek the same head -> grid-wide parallelism, and
// nested for_each just enqueues one ranged entry per level (no compounding).
//
// The desc lives in a WS-side pool (never recycled within a launch — the pool is
// re-zeroed per generate_on_device, i.e. per flow — so a late peeker that already
// read the tagged pointer can always safely read desc->n / desc->next_chunk and
// no-op on exhaustion, with NO use-after-free). The ring element stays 8 bytes:
// the tagged DESC pointer ((uintptr_t)desc | WS_WIDE_TAG) is stored; consumers
// test the low bit. Gallatin/cudaMalloc give >=16-byte alignment so the low 4
// bits are free.
// ---------------------------------------------------------------------------
struct WideTaskDesc {
    GpuTaskBase*        task       = nullptr;  ///< the real for_each child (bs==1)
    unsigned long long  n          = 0;        ///< range size == task->n_threads_in_task
    unsigned long long  next_chunk = 0;        ///< chunk claim cursor; atomicAdd(CHUNK)
    unsigned long long  ran        = 0;        ///< logical_tids completed; finisher: ran==n
};

static constexpr uintptr_t WS_WIDE_TAG = 0x1;
// Sentinel returned by peek_head when the head moved under the peeker (head-of-
// line ranged entry was just consumed) — caller re-loops rather than dereferences.
#define WS_RANGE_GONE ((GpuTaskBase*)0x1)

__host__ __device__ inline bool ws_is_wide(GpuTaskBase* p) {
    return ((uintptr_t)p & WS_WIDE_TAG) != 0;
}
__host__ __device__ inline WideTaskDesc* ws_untag(GpuTaskBase* p) {
    return (WideTaskDesc*)((uintptr_t)p & ~(uintptr_t)0xF);
}
__host__ __device__ inline GpuTaskBase* ws_tag(WideTaskDesc* d) {
    return (GpuTaskBase*)((uintptr_t)d | WS_WIDE_TAG);
}

#ifndef WS_WIDE_CHUNK
#define WS_WIDE_CHUNK 1024u   ///< logical_tids claimed per chunk (4 grid-stride passes @ BLK=256)
#endif

// ---------------------------------------------------------------------------
// WSRing — lock-free MPMC claim ring (the work store unit).
//
// Promoted from Increment 1's single global ring (the fallback_* fields). One
// WSRing is instantiated per (SM shard, size class) plus one global intake ring
// (Phase 3). Producers atomicAdd `tail` to claim a slot, write the Task*, then
// release-fence + set the per-slot `ready` flag so a consumer that already
// claimed the slot sees a fully-written pointer. Consumers atomicAdd/CAS `head`
// to claim a slot only when head < tail.
//
// PHASE 3a uses only push() / pop() (one task at a time). bulk_claim() and
// bulk_steal() (coalesced multi-slot claims for the wave loop) land in 3b — left
// as TODO below so the struct is stable.
//
// Capacity must be a power of two (mask, not modulo). PHASE 3a assumes the ring
// does not wrap past in-flight capacity within a shard; push() returns false on
// a full ring so the caller can spill to intake (billion-scale path, 3d).
// ---------------------------------------------------------------------------
template <typename Task = GpuTaskBase*>
struct WSRing {
    Task*               buf      = nullptr;  ///< [capacity]
    int*                ready    = nullptr;  ///< [capacity] per-slot publish flag
    uint64_t            capacity = 0;        ///< power of two
    unsigned long long  head     = 0;        ///< consumer claim cursor
    unsigned long long  tail     = 0;        ///< producer claim cursor

    __device__ uint64_t mask() const { return capacity - 1; }

    // --- non-empty bitmap hook (perf: O(log) "any work?" vs O(num_rings) scan) ---
    // Each ring owns one bit in a global 2-level bitmap (words[] + a summary word,
    // bit w of summary set iff words[w]!=0). INVARIANT (the safety crux): a push
    // SETs the bit AFTER publishing; the bit is CLEARED only by a consumer that
    // observed the ring empty (with recheck). So a non-empty ring ALWAYS has its
    // bit set (push wins; clear only on observed-empty) => summary==0 reliably
    // means "every ring empty". Stale-SET (bit set, ring since drained) is
    // harmless and self-corrected by the next consumer that probes-and-finds-empty.
    unsigned long long* ne_word    = nullptr;  ///< bitmap word holding this ring's bit (nullptr => disabled)
    unsigned long long  ne_mask    = 0;        ///< 1<<(bit within ne_word)
    unsigned long long* ne_summary = nullptr;  ///< summary word (1 bit per bitmap word)
    unsigned long long  ne_summask = 0;        ///< 1<<(this ring's word index)

    __device__ void ne_set_nonempty() {
        if (ne_word == nullptr) return;
        atomicOr(ne_word, ne_mask);
        atomicOr(ne_summary, ne_summask);      // conservative: unconditionally set summary
    }
    // Consumer observed head>=tail. Clear the bit, then RE-CHECK occupancy; if a
    // concurrent push refilled, re-set (never leave a non-empty ring bit clear).
    __device__ void ne_clear_if_empty() {
        if (ne_word == nullptr) return;
        atomicAnd(ne_word, ~ne_mask);
        __threadfence();
        if (atomicAdd((unsigned long long*)&tail, 0ull) >
            atomicAdd((unsigned long long*)&head, 0ull)) { ne_set_nonempty(); return; }  // refilled
        // Clear the summary bit only when this whole word is zero; recheck after to
        // catch a concurrent push into a sibling ring of the same word.
        if (atomicAdd(ne_word, 0ull) == 0ull) {
            atomicAnd(ne_summary, ~ne_summask);
            __threadfence();
            if (atomicAdd(ne_word, 0ull) != 0ull) atomicOr(ne_summary, ne_summask);
        }
    }

    // Producer: push a task. Returns false if the ring is full (claimed slot
    // would lap an unconsumed head) — caller spills to intake. Publishes via a
    // release fence + per-slot ready flag (acquire side spins on it in pop).
    //
    // SPILL-SAFE FULL CHECK (Phase 3d): a naive atomicAdd(&tail,1)-then-test
    // BURNS a slot index on overflow — the would-be producer advanced tail but
    // never publishes ready[slot], so a consumer that later claims that index
    // spins forever on the ready flag. To make the false return recoverable
    // (caller spills to intake) we must NOT consume an index unless there is
    // room. CAS-advance tail only when (tail - head) < capacity; on a full ring
    // return false WITHOUT moving tail, leaving the ring consistent.
    __device__ bool push(Task t) {
        unsigned long long idx;
        for (;;) {
            unsigned long long tl = atomicAdd((unsigned long long*)&tail, 0ull);
            unsigned long long h  = atomicAdd((unsigned long long*)&head, 0ull);
            // tl >= h always (tail leads head); occupancy == tl - h.
            if ((tl - h) >= capacity) {
                return false;             // full — caller spills, no slot burned
            }
            if (atomicCAS((unsigned long long*)&tail, tl, tl + 1ull) == tl) {
                idx = tl;                 // we own slot `idx`
                break;
            }
            // lost the CAS race; re-snapshot and retry
        }
        uint64_t slot = idx & mask();
        buf[slot] = t;
        __threadfence();                  // publish pointer before ready flag
        atomicExch(&ready[slot], 1);
        ne_set_nonempty();                // mark this ring non-empty AFTER publish
        return true;
    }

    // Consumer: pop one task, or nullptr if observably empty. CAS-claims a head
    // index only when head < tail, then acquire-spins on the slot's ready flag.
    __device__ Task pop() {
        for (;;) {
            unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
            unsigned long long t = atomicAdd((unsigned long long*)&tail, 0ull);
            if (h >= t) { ne_clear_if_empty(); return nullptr; }   // observably empty
            if (atomicCAS((unsigned long long*)&head, h, h + 1ull) != h) continue;  // lost race
            uint64_t slot = h & mask();
            while (atomicAdd(&ready[slot], 0) == 0) __threadfence();  // acquire
            __threadfence();
            Task v = buf[slot];
            atomicExch(&ready[slot], 0);                 // reset for reuse
            return v;
        }
    }

    __device__ bool observed_empty() {
        unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
        unsigned long long t = atomicAdd((unsigned long long*)&tail, 0ull);
        return h >= t;
    }

    // Consumer: claim a CONTIGUOUS run of up to `want` slots in ONE atomic.
    // Returns the base index of the granted run and writes the granted count to
    // *n_granted (0 if empty, possibly < want near the tail). This is the wave-
    // loop coalescing primitive: one head CAS amortized over a whole block's
    // worth of tasks instead of `want` separate pop() CASes.
    //
    // Double-claim safety: the granted run [base, base+granted) is reserved by
    // the single successful CAS advancing head, so no two consumers ever get
    // overlapping runs. We clamp granted to the snapshotted (tail - head) so we
    // never claim past published producers; if tail advances between snapshot
    // and CAS that's fine (we just claimed fewer than were available).
    __device__ unsigned long long bulk_claim(uint32_t want, uint32_t* n_granted) {
        for (;;) {
            unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
            unsigned long long t = atomicAdd((unsigned long long*)&tail, 0ull);
            if (h >= t) { ne_clear_if_empty(); *n_granted = 0; return 0; }  // observably empty
            unsigned long long avail = t - h;
            uint32_t grant = (avail < (unsigned long long)want) ? (uint32_t)avail : want;
            if (atomicCAS((unsigned long long*)&head, h, h + grant) != h) continue;  // lost race, retry
            *n_granted = grant;
            return h;                                            // base index of the run
        }
    }

    // Thief: identical to bulk_claim against this (peer) ring — the head cursor
    // is the single point of arbitration, so owner and thief contend on the same
    // atomic and never double-claim. Callers pass a SMALLER `want` when stealing
    // (steal-half heuristic) so a thief doesn't drain a victim about to run it.
    __device__ unsigned long long bulk_steal(uint32_t want, uint32_t* n_granted) {
        return bulk_claim(want, n_granted);
    }

    // Materialize one claimed slot: acquire-spin on its ready flag (a producer
    // may have claimed the slot but not yet published the pointer), read it, and
    // reset the flag for reuse. `idx` is an absolute claim index from bulk_claim.
    __device__ Task read_claimed(unsigned long long idx) {
        uint64_t slot = idx & mask();
        while (atomicAdd(&ready[slot], 0) == 0) __threadfence();  // acquire
        __threadfence();
        Task v = buf[slot];
        atomicExch(&ready[slot], 0);                             // reset for reuse
        return v;
    }

    // PEEK-HEAD (wide-for_each piecemeal dequeue): read the head entry WITHOUT
    // advancing head and WITHOUT resetting its ready flag — the entry stays in the
    // ring so other consumers can also peek it (a ranged entry is head-of-line and
    // is drained chunk-by-chunk until exhausted, then advance_past consumes it).
    // Returns:
    //   nullptr        — observably empty
    //   WS_RANGE_GONE  — head moved while we were acquiring (entry just consumed);
    //                    caller should re-loop (don't dereference)
    //   else           — the published head entry (may be a tagged ranged entry)
    // *out_idx receives the absolute head index (for a later advance_past).
    __device__ Task peek_head(unsigned long long* out_idx) {
        unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
        unsigned long long t = atomicAdd((unsigned long long*)&tail, 0ull);
        if (h >= t) return nullptr;                              // observably empty
        uint64_t slot = h & mask();
        // Acquire the published pointer. If ready stays 0 AND head advanced, the
        // entry we targeted was consumed by the exhaustion winner — bail with
        // WS_RANGE_GONE instead of spinning forever on a reset flag.
        while (atomicAdd(&ready[slot], 0) == 0) {
            if (atomicAdd((unsigned long long*)&head, 0ull) != h) { *out_idx = h; return WS_RANGE_GONE; }
            __threadfence();
        }
        __threadfence();
        *out_idx = h;
        return buf[slot];                                        // do NOT reset ready / advance head
    }

    // Advance head past the ranged slot at absolute index `h` (the cursor is
    // exhausted). Exactly one caller's CAS wins; that caller resets the slot's
    // ready flag (AFTER head advanced, so a late peeker re-reads head and bails
    // with WS_RANGE_GONE rather than seeing a reset flag at the old index).
    __device__ bool advance_past(unsigned long long h) {
        if (atomicCAS((unsigned long long*)&head, h, h + 1ull) != h) return false;
        uint64_t slot = h & mask();
        atomicExch(&ready[slot], 0);                             // reset for ring reuse
        return true;
    }

    // Consumer: claim the head entry ONLY if it is a NORMAL task, never a tagged
    // WIDE ranged desc. Closes the peek-then-bulk_claim(1) TOCTOU on the mixed
    // intake ring (seed/spilled normal tasks AND tagged WIDE descs share it): the
    // wide-ness check and the head-advancing CAS are atomic w.r.t. `head`, so a
    // WIDE desc can never be consumed as a normal task and later dereferenced as a
    // GpuTaskBase* at an odd (tagged) address -> misaligned access. WIDE descs
    // stay head-of-line for the peek_head/state==3 chunk-drain path (consumed by
    // advance_past on cursor exhaustion).
    //   *got_wide=true                 -> head is a WIDE desc; NOT claimed (ret 0).
    //   *got_wide=false, *n_granted==1 -> claimed normal head; returns its absolute
    //                                     index (caller materializes via read_claimed).
    //   *got_wide=false, *n_granted==0 -> observably empty.
    __device__ unsigned long long claim_one_nonwide(bool* got_wide, uint32_t* n_granted) {
        *got_wide = false;
        for (;;) {
            unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
            unsigned long long t = atomicAdd((unsigned long long*)&tail, 0ull);
            if (h >= t) { ne_clear_if_empty(); *n_granted = 0; return 0; }  // observably empty
            uint64_t slot = h & mask();
            // Acquire the published head entry to inspect its tag. If head moves
            // while we wait, the targeted entry was consumed — re-snapshot.
            bool moved = false;
            while (atomicAdd(&ready[slot], 0) == 0) {
                if (atomicAdd((unsigned long long*)&head, 0ull) != h) { moved = true; break; }
                __threadfence();
            }
            if (moved) continue;
            __threadfence();
            Task entry = buf[slot];
            if (entry != WS_RANGE_GONE && ws_is_wide(entry)) {   // WIDE desc head-of-line
                *got_wide = true; *n_granted = 0; return 0;       // leave for peek-head path
            }
            // Normal entry: CAS head h->h+1 so we consume EXACTLY the verified
            // entry. buf[h] is stable from publish until slot reuse (which needs
            // head past h AND tail to wrap +capacity — impossible in this window).
            if (atomicCAS((unsigned long long*)&head, h, h + 1ull) != h) continue;  // lost; retry
            *n_granted = 1;
            return h;
        }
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

    // Opt OUT of the CDP fast path (typed_reduce_kernel / typed_run_kernel via
    // launch_custom_kernel). On a persistent megakernel a fire-and-forget child
    // launch + a round-style deferred continuation don't compose (no join, the
    // continuation can't observe the child's result). REDUCE/CLOSE-ending tasks
    // therefore take the inline accumulate-into-reducer_ptr + finalize-to-future
    // path in FlowTask::run() instead. Read by executor_supports_cdp_fast_path<>.
    static constexpr bool supports_cdp_fast_path = false;

    // --- topology / scheduling state (see design doc § Topology) ---
    uint32_t            num_sms          = 0;   ///< probed at construction
    uint32_t            resident_blocks  = 0;   ///< R ~= 2 * num_sms (worker count)
    uint32_t            smem_bytes       = EXECUTOR_SMEM_SIZE_DEFAULT;

    // --- PHASE 3a: per-SM sharded, size-bucketed work store ---------------
    // sm_queues is a [num_sms * WS_N_SIZE_CLASSES] array of WSRings. A block
    // resident on SM shard `s` drains sm_queues[s*classes + cls] cheaply (local)
    // and STEALS from a peer shard's ring only when its own shard is dry. `intake`
    // is the single global overflow/seed ring (billion-scale path; checked before
    // peer-stealing). PHASE 3a routes every task to class 0 (bs==1); size-class
    // routing turns on in Phase 3c.
    //
    // PHASE 3c: one queue per EXACT power-of-two block_size (cooperative-team
    // width), so a wave that drains queue `c` is strictly width-homogeneous
    // (every task has block_size == 2^c). Homogeneity is what keeps the wave's
    // block barriers legal — the whole block configures to ONE team width per
    // wave. block_size is always a power of two (cg::tiled_partition requires
    // it), capped at ExecutorBlockSize, so the classes are bs = 1,2,4,...,256:
    //   class c  <->  block_size == (1u << c),  c in [0, 8] for ExecutorBlockSize=256.
    static constexpr uint32_t WS_N_SIZE_CLASSES = 9;  // log2(256)+1

    WSRing<Task>*       sm_queues = nullptr;   ///< [num_sms * WS_N_SIZE_CLASSES]
    WSRing<Task>        intake;                 ///< global overflow / host seed (may hold WIDE descs)
    // PHASE 3d OVERFLOW SPILL: a per-SM ring that fills (large-fan-out flow with
    // more live tasks than the modest per-(SM,class) ring holds) spills the task
    // here. KEPT SEPARATE from `intake` because intake also stores tagged WIDE
    // for_each descs consumed by a peek-head protocol; mixing normal tasks and
    // wide descs in one ring makes the peek/claim race reinterpret a tagged desc
    // as a GpuTaskBase* (misaligned deref). `spill` only ever holds NORMAL tasks,
    // so find_work_bulk drains it with a plain bulk_claim (no tag ambiguity).
    // Sized to the workload (the spill target), so it carries the bulk of a
    // large flow while the per-SM rings stay small + fast.
    WSRing<Task>        spill;

    // --- non-empty bitmap (perf: O(log) "any work?" instead of an O(num_rings)
    // scan of all sm_queues+spill+intake). One bit per ring set on push / cleared
    // on observed-empty (see WSRing::ne_*). Layout: a single cudaMalloc of
    // (nonempty_nwords + 1) words — [0..nwords-1] = the per-ring bits, [nwords] =
    // the summary word (bit w set iff word w != 0). find_work_bulk's peer-steal
    // sweep and runnable_empty() short-circuit when the summary is 0 (every ring
    // empty — the common quiescent case where the old 1180-ring scan burned ~2.5ms
    // of contended atomics). Ring bit index = shard*classes+class; spill = N_rings,
    // intake = N_rings+1. Disabled (words==nullptr) if rings exceed one summary
    // word (64 words => 4096 rings); then the scans fall back to the full loop.
    unsigned long long* nonempty_words   = nullptr;  ///< [nonempty_nwords + 1] (bits + summary)
    uint32_t            nonempty_nwords   = 0;        ///< 0 => bitmap disabled (fall back to scan)

    __device__ unsigned long long ne_summary_load() const {
        // RELAXED volatile load, NOT atomicAdd(,0): read by every block every idle
        // iteration; an RMW on the single summary word serializes all blocks. A
        // stale read is safe — this is a find-work hint, never a correctness gate.
        return (nonempty_words != nullptr)
                   ? *(volatile unsigned long long*)&nonempty_words[nonempty_nwords]
                   : 1ull;  // disabled => "maybe non-empty" => always take the full scan
    }

    // --- deferred-free queue (WS region reclamation) --------------------------
    // The bulk-sync executor's defer_free uses a round-keyed grace counter to
    // reclaim per-task scratch at a round boundary. The WS executor has NO rounds
    // — one persistent launch with a clear END boundary (launch_tasks returns
    // after the grid drains). So defer_free just appends the pointer here and a
    // single drain kernel global_free()s every entry at the end of the WS region.
    // No epochs, no grace, no per-task hot-path reclamation: memory accumulates
    // for the duration of one launch (bounded by peak live scratch) and is freed
    // in bulk afterward. `grace` is accepted (ABI) but ignored.
    WSRing<Task>        free_queue;            ///< deferred frees; drained post-megakernel

    // --- PENDING (future-blocked) store — HolderQueue analogue (Phase 4) -----
    // A task whose run() can't proceed yet (unresolved future input, or a reduce
    // EXTRACT waiting on its contributor count) lives HERE, separate from the
    // runnable sm_q rings, so it isn't busy-polled. Single global active/passive
    // pair: defer() and the megakernel's readiness gate push to pending[active];
    // a CAS-elected coordinator drains when the runnable frontier is empty by
    // flipping `pending_active` then classifying the snapshot (ready->submit to
    // sm_q, ready&&skipped->cancel, !ready->requeue). A full pass with zero
    // progress fires the skip-cancel close pass (deadlock-breaker). Pending tasks
    // stay counted in outstanding_tasks, so termination can't fire with blocked
    // work resident. (See holder_queue.cuh / task_executor.cuh drain_holder_queue.)
    WSRing<Task>        pending[2];
    unsigned int        pending_active        = 0;   ///< active index (0/1)
    unsigned int        drain_in_progress     = 0;   ///< CAS election: one coordinator at a time
    unsigned int        pending_progress      = 0;   ///< set by any worker that submits/cancels a pass

    // --- termination detection (see design doc § Termination) ---
    // increment-BEFORE-publish; decrement AFTER a task's children are published.
    // outstanding_tasks is the SOLE authority and is topology-independent — the
    // many queues do not change termination correctness, only the idle sweep.
    unsigned long long  outstanding_tasks = 0;
    int                 idle_workers       = 0;

#ifdef ANDES_WS_PROFILE
    // clock64 instrumentation (gated). Localizes the megakernel's per-launch spin:
    // is it idle iterations spent WHILE work is still outstanding (finalize/drain-
    // handshake-bound) or AFTER the flow drained (termination/steal-sweep-bound)?
    unsigned long long  prof_idle_iters       = 0;  ///< empty-fetch idle iterations (leader-counted)
    unsigned long long  prof_idle_iters_outst = 0;  ///< ...of those, observed with outstanding_tasks>0
    unsigned long long  prof_max_block_cycles = 0;  ///< max over blocks of megakernel run cycles (per launch)
    // Sub-call attribution of the per-launch spin (clock64 deltas, summed over the
    // leader's fetch-phase calls across all blocks/iterations).
    unsigned long long  prof_cyc_findwork     = 0;  ///< total cycles in find_work_bulk()
    unsigned long long  prof_cyc_drain        = 0;  ///< total cycles in drain_pending() (where runnable_empty lives)
    unsigned long long  prof_cyc_term         = 0;  ///< total cycles in termination_reached()
    unsigned long long  prof_runnable_empty_calls = 0;  ///< # of ~1190-ring runnable_empty() scans
#endif

    // In-flight RUNNABLE tasks: bumped when a worker CLAIMS a runnable task to
    // run, decremented after the task's run() returns. Distinct from outstanding
    // (which also counts queued + pending). The pending drain must wait for true
    // QUIESCENCE of the runnable frontier — rings empty AND no task mid-run — so a
    // reduce EXTRACT in the pending queue is popped only after every surviving
    // contributor of the current wave has finished accumulating. (Rings going
    // empty isn't enough: a just-popped contributor task is still running.)
    unsigned long long  running_tasks      = 0;

    // --- wide-for_each desc pool (peek-head piecemeal dequeue) ----------------
    // Bump-allocated, NOT recycled within a launch (re-zeroed per
    // generate_on_device == per flow), so a late peeker never dereferences a
    // reused desc. Exhaustion -> submit falls back to the plain class-0 path
    // (still grid-strided within one block — correct, just not grid-wide).
    WideTaskDesc*       wide_pool      = nullptr;
    unsigned long long  wide_pool_cap  = 0;
    unsigned long long  wide_pool_next = 0;

    // --- epoch-based reclamation (deferred; nullptr for now) ---
    unsigned long long  global_epoch      = 0;
    unsigned long long* local_epoch        = nullptr;

    // Map a task's block_size (a power of two, cooperative-team width) to its
    // size class = log2(block_size). Each class is an EXACT width, so a wave
    // draining one class is width-homogeneous. (Rounds non-pow2 up to the next
    // power of two defensively, but block_size is always a power of two.)
    //   bs 1->0  2->1  4->2  8->3  16->4  32->5  64->6  128->7  256->8
    __host__ __device__ static uint32_t size_class(uint32_t bs) {
        uint32_t c = 0, w = 1;
        while (w < bs && c + 1 < WS_N_SIZE_CLASSES) { w <<= 1; ++c; }
        return c;
    }
    // Inverse: the exact team width a wave from class `cls` must configure to.
    __host__ __device__ static uint32_t width_of_class(uint32_t cls) {
        return 1u << cls;
    }

    __device__ WSRing<Task>* sm_q(uint32_t shard, uint32_t cls) {
        return &sm_queues[shard * WS_N_SIZE_CLASSES + cls];
    }

    // Grid cap for operator CDP child launches (e.g. the fast-reduce path in
    // task.cuh launches typed_reduce_kernel<<<min(n_blocks, max_blocks()),...>>>).
    // Mirrors BulkSyncExecutor::max_blocks(). NOTE: such launches fire from inside
    // a task body running on the persistent megakernel — fire-and-forget + bounded,
    // but a heavy CDP-launching operator is a perf/occupancy watch item.
    __device__ uint32_t max_blocks() const { return num_sms * 32; }

    // =====================================================================
    // Device-side front-end surface (the ExecutorBackend contract).
    // =====================================================================

    /// Make `t` runnable. `epoch_token` is ignored (no rounds) — accepted only
    /// to match the front-end's submit(task, round) call shape so operation
    /// run() bodies need no edits.
    ///
    /// TERMINATION (see design doc § Termination, increment-before-publish):
    /// bumps outstanding_tasks BEFORE the task pointer becomes visible in the
    /// ring, so a worker that observes an empty ring and re-reads outstanding
    /// can never miss an in-flight task. The parent's own decrement happens
    /// AFTER all its children are published (done by the megakernel loop, not
    /// here).
    ///
    /// PHASE 3a: routes to the SPAWNING block's local SM shard (locality — a
    /// child lands near its parent and is preferentially run/stolen by a
    /// co-resident block). Class 0 only in 3a (size_class routing on in 3c).
    /// outstanding_tasks is bumped BEFORE the push (increment-before-publish).
    __device__ uint32_t current_shard() {
        // De-risked default: shard by blockIdx.x % num_sms (trivially stable).
        // %smid sharding is a measured optimization behind WS_SHARD_BY_SMID.
#ifdef WS_SHARD_BY_SMID
        uint32_t smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        return smid % num_sms;
#else
        return (uint32_t)(blockIdx.x % num_sms);
#endif
    }

    __device__ void submit(Task t, uint32_t /*epoch_token*/) {
        andes_assert(t != nullptr, "ws submit: null task\n");
#ifdef WS_TRACE
        printf("[WS submit] task=%p bs=%u nthreads=%u outstanding->%llu\n",
               (void*)t, t->block_size, t->n_threads_in_task,
               (unsigned long long)(atomicAdd((unsigned long long*)&outstanding_tasks,0ull)+1));
#endif
        atomicAdd(&outstanding_tasks, 1ull);  // increment BEFORE publish
        // PHASE 3c: route by exact block_size to the spawning block's local SM
        // shard, size-class queue.
        //
        // block_size is the cooperative-team width (a power of two <= 256). It
        // routes to a size-class queue; the megakernel runs that class as sub-warp
        // tiles (bs<=32) or full-batch multi-warp teams (bs in {64,128,256}, every
        // tile constructing the block-collective cg::tiled_partition<bs> uniformly
        // — the rule the GPU probes pinned down). bs > ExecutorBlockSize cannot
        // form a tile in one block (no tiled_partition wider than the block).
        const uint32_t bs = t->block_size;
        andes_assert(bs <= ExecutorBlockSize,
                     "ws: task block_size=", bs, " > ExecutorBlockSize=",
                     ExecutorBlockSize, " cannot run inline on one block\n");

        // WIDE for_each (bs==1, N > threshold): convert to a ranged desc and push
        // ONE tagged entry to the GLOBAL intake ring (peek-first there) so EVERY
        // block can peek the same head and drain chunks concurrently (grid-wide).
        // outstanding_tasks was already bumped once above; the desc is one logical
        // task, decremented once by the retire-once finisher.
        if (bs == 1 && t->n_threads_in_task >= (uint64_t)WS_WIDE_CHUNK) {
            unsigned long long idx = atomicAdd(&wide_pool_next, 1ull);
            if (idx < wide_pool_cap) {
                WideTaskDesc* d = &wide_pool[idx];
                d->task = t; d->n = t->n_threads_in_task;
                d->next_chunk = 0; d->ran = 0;
                __threadfence();                       // publish desc fields before tagged ptr
                if (intake.push(ws_tag(d))) return;    // pushed as a grid-wide ranged entry
                // intake full -> abandon this pool slot (the pool isn't recycled
                // within a launch anyway) and fall through to the class-0 path.
                // A FATAL assert here is doubly bad: under a near-full Gallatin
                // pool (e.g. the 25M det-aggregate-nested workload) the assert
                // faults while allocating its OWN error string inside Gallatin ->
                // "unspecified launch failure" with no clean message. Degrade
                // gracefully instead — see the pool-exhausted fallthrough below.
            }
            // wide_pool exhausted OR intake full -> plain class-0 path: a bs==1
            // task runs its whole [0,N) range grid-strided on ONE block
            // (ws_run_bs1_task loops all logical_tids — correct, just not grid-wide).
        }

        const uint32_t cls = size_class(bs);
        // PHASE 3d: per-SM ring is sized to a fraction of the workload (256k/class
        // by default), so a large-fan-out flow (1M-25M tasks live) overflows it.
        // On a full local ring, SPILL the task to the global intake ring — it's
        // consumed by find_work_bulk step 3 (one-at-a-time, deriving the wave's
        // class from the task's own block_size) exactly like a normal task. This
        // removes the ring-capacity ceiling: total live capacity becomes
        // (per-SM rings) + intake, and intake is sized for the whole workload.
        if (!sm_q(current_shard(), cls)->push(t)) {
            bool ok = spill.push(t);
            andes_assert(ok,
                "WS: both local ring (class ", cls, ") and global spill ring are "
                "full — raise intake_capacity (generate_native) for this "
                "workload's peak live-task count.\n");
            (void)ok;
        }
    }

    /// Task not ready (unresolved future input). Re-attempted later; counts as
    /// outstanding until resolved or cancelled (deadlock-breaker: cancel the
    /// whole pending set if a full pass makes zero progress — design doc).
    ///
    /// PHASE 4: a future-blocked task is routed to the PENDING store (active
    /// ring), NOT the runnable sm_q rings — so it is examined only on a drain
    /// pass (when the runnable frontier is empty), never busy-polled. It counts
    /// toward outstanding_tasks (bump here) so termination can't fire while it's
    /// blocked; the count is released exactly once when the drain either submits
    /// it (the megakernel's post-run decrement fires when it finally runs) or
    /// cancels it (the drain/close pass decrements). See drain_pending().
    __device__ void defer(Task t) {
        andes_assert(t != nullptr, "ws defer: null task\n");
#ifdef WS_TRACE
        printf("[WS defer] task=%p bs=%u ready=%d outstanding->%llu\n",
               (void*)t, t->block_size, (int)t->ready(),
               (unsigned long long)(atomicAdd((unsigned long long*)&outstanding_tasks,0ull)+1));
#endif
        atomicAdd(&outstanding_tasks, 1ull);  // pending work stays counted
        pending[atomicAdd(&pending_active, 0u)].push(t);
    }

    /// Retire `p` for reclamation. The WS executor has no rounds, so the bulk-
    /// sync `grace`/rounds_remaining semantics collapse to "free at the end of the
    /// WS region": append `p` to the free_queue; a single drain kernel
    /// (ws_free_drain_kernel) global_free()s every entry after the megakernel
    /// returns. `grace` is accepted for ABI compatibility with the front-end's
    /// defer_free(p, rounds) call shape but is IGNORED (no per-task round timing
    /// to honor). Safe because every defer_free'd pointer (aggregate phase scratch,
    /// per-leaf vectors, etc.) only needs to outlive the flow, which the
    /// end-of-region drain guarantees. nullptr is dropped.
    __device__ void defer_free(void* p, uint32_t /*grace*/ = 0) {
        if (p == nullptr) return;
        free_queue.push(reinterpret_cast<Task>(p));
    }

    /// Shared-memory allocator factory — mirrors Executor::init_allocator so the
    /// megakernel constructs the same per-block bump allocator process_tasks_kernel
    /// hands every task body.
    __device__ smem_allocator init_allocator(uint32_t* smem, uint32_t n_bytes_smem) {
        return smem_allocator(smem, n_bytes_smem);
    }

    // =====================================================================
    // Host-side lifecycle (NOT part of ExecutorBackend — backend-specific).
    // =====================================================================

    struct Builder {
        uint32_t resident_blocks_  = 0;     ///< 0 => auto
        uint64_t ring_capacity_    = 1u << 16;  ///< per-(SM,class) ring, power of two
        uint64_t intake_capacity_  = 1u << 20;  ///< global intake, power of two
        uint32_t smem_bytes_       = EXECUTOR_SMEM_SIZE_DEFAULT;

        __host__ Builder& resident_blocks(uint32_t n) { resident_blocks_ = n; return *this; }
        __host__ Builder& ring_capacity(uint64_t n)   { ring_capacity_ = n; return *this; }
        __host__ Builder& intake_capacity(uint64_t n) { intake_capacity_ = n; return *this; }
        // Back-compat alias: older tests/call sites pass a single "fallback"
        // capacity meaning "size the work store to the whole workload". Map it
        // to BOTH the per-SM ring capacity and intake (3a has no spill yet, so a
        // single skewed shard must be able to hold the whole workload).
        __host__ Builder& fallback_capacity(uint64_t n){ ring_capacity_ = n; intake_capacity_ = n; return *this; }
        __host__ Builder& smem_bytes(uint32_t n)       { smem_bytes_ = n; return *this; }

        __host__ my_type* build() {
            return my_type::generate_native(
                resident_blocks_, ring_capacity_, intake_capacity_, smem_bytes_);
        }
    };

    __host__ static Builder builder() { return Builder{}; }

    __host__ static uint64_t next_pow2_u64(uint64_t v) {
        if (v < 2) return 1;
        uint64_t p = 1; while (p < v) p <<= 1; return p;
    }

    // ---- WS-NATIVE host setup -------------------------------------------------
    // The canonical WS construction: (resident_blocks=0 => autodetect, per-SM ring
    // capacity, intake capacity, smem). Named generate_native (not the overloaded
    // generate_on_device) to avoid an overload-resolution AMBIGUITY with the
    // bulk-sync-shaped compat generate_on_device below — a 4-int-literal call like
    // (10,1000,100,64) is ambiguous between (uint32,uint64,uint64,uint32) and the
    // compat (uint32,uint32,uint64,uint64,uint32). The debug tests + the Builder
    // call generate_native directly; the correctness suite calls generate_on_device.
    //
    // Allocates the [num_sms * WS_N_SIZE_CLASSES] sm_queues array + each ring's
    // buf/ready, plus the intake/pending/free/wide structures. Capacities are
    // rounded up to a power of two (WSRing uses a mask).
    __host__ static my_type* generate_native(uint32_t resident_blocks,
                                             uint64_t ring_capacity,
                                             uint64_t intake_capacity,
                                             uint32_t smem_bytes = EXECUTOR_SMEM_SIZE_DEFAULT) {

        my_type* host_version = gpu_error::get_host_version();

        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
        host_version->num_sms = (uint32_t)sm_count;

        // Default R = min(2*num_SMs, measured occupancy * num_SMs). The megakernel
        // is persistent, so we must NOT launch more blocks than can be co-resident
        // (an over-subscribed grid would deadlock). See design doc § Occupancy.
        if (resident_blocks == 0) {
            int max_active_per_sm = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &max_active_per_sm, ws_megakernel<my_type>,
                (int)ExecutorBlockSize, (size_t)smem_bytes);
            uint32_t occ_cap = (uint32_t)max_active_per_sm * host_version->num_sms;
            uint32_t two_x   = 2u * host_version->num_sms;
            resident_blocks  = (two_x < occ_cap) ? two_x : occ_cap;
            if (resident_blocks == 0) resident_blocks = host_version->num_sms;  // floor
        }
        host_version->resident_blocks = resident_blocks;
        host_version->smem_bytes      = smem_bytes;
        host_version->outstanding_tasks = 0;
        host_version->idle_workers      = 0;
        host_version->global_epoch      = 0;
        host_version->local_epoch       = nullptr;
#ifdef ANDES_WS_PROFILE
        host_version->prof_idle_iters       = 0;
        host_version->prof_idle_iters_outst = 0;
        host_version->prof_max_block_cycles = 0;
        host_version->prof_cyc_findwork     = 0;
        host_version->prof_cyc_drain        = 0;
        host_version->prof_cyc_term         = 0;
        host_version->prof_runnable_empty_calls = 0;
#endif

        const uint64_t rcap = next_pow2_u64(ring_capacity);
        const uint64_t icap = next_pow2_u64(intake_capacity);
        // Auxiliary rings (pending pair, free_queue) and the wide-desc pool do NOT
        // scale with the runnable spill volume — pending holds only future-blocked
        // continuations, free_queue holds per-task scratch pointers, both bounded
        // by CONCURRENTLY-live tasks, not the total fanned-out workload. Decouple
        // their size from a (possibly huge) intake so a 64M intake doesn't multiply
        // into multi-GB of aux rings. Cap at 4M entries each.
        const uint64_t pcap = (icap < (1ull << 22)) ? icap : (1ull << 22);
        const uint32_t n_rings = host_version->num_sms * WS_N_SIZE_CLASSES;

        // Non-empty bitmap: 1 bit per ring (sm_queues[0..n_rings-1], spill=n_rings,
        // intake=n_rings+1) + a summary word. Allocate it FIRST (its device address
        // must be wired into each ring's ne_* before the rings move to device). One
        // alloc of (nwords+1): [0..nwords-1] bits, [nwords] summary. Disabled if
        // nwords>64 (one summary word covers <=64 words => 4096 rings).
        const uint32_t total_bits = n_rings + 2;
        const uint32_t nwords     = (total_bits + 63u) / 64u;
        unsigned long long* ne_arr = nullptr;
        if (nwords <= 64) {
            cudaMalloc(&ne_arr, sizeof(unsigned long long) * (nwords + 1));
            cudaMemset(ne_arr, 0, sizeof(unsigned long long) * (nwords + 1));
            host_version->nonempty_words  = ne_arr;
            host_version->nonempty_nwords = nwords;
        } else {
            host_version->nonempty_words  = nullptr;   // disabled => scans fall back
            host_version->nonempty_nwords = 0;
        }
        // Wire one ring's ne_* fields to global bit index `bi` (no-op if disabled).
        auto wire_ne = [&](WSRing<Task>& r, uint32_t bi) {
            if (ne_arr == nullptr) return;
            uint32_t w = bi >> 6;
            r.ne_word    = &ne_arr[w];
            r.ne_mask    = 1ull << (bi & 63u);
            r.ne_summary = &ne_arr[nwords];
            r.ne_summask = 1ull << w;
        };

        // Build the [num_sms*classes] WSRing array on the host, allocating each
        // ring's device buffers, then move the array to device.
        WSRing<Task>* host_rings = gpu_error::get_host_version(n_rings);
        for (uint32_t i = 0; i < n_rings; ++i) {
            host_rings[i].capacity = rcap;
            host_rings[i].head = 0;
            host_rings[i].tail = 0;
            cudaMalloc(&host_rings[i].buf,   sizeof(Task) * rcap);
            cudaMalloc(&host_rings[i].ready, sizeof(int)  * rcap);
            cudaMemset(host_rings[i].buf,   0, sizeof(Task) * rcap);
            cudaMemset(host_rings[i].ready, 0, sizeof(int)  * rcap);
            wire_ne(host_rings[i], i);
        }
        host_version->sm_queues = gpu_error::move_to_device(host_rings, n_rings);

        // Intake ring (lives by value in the struct).
        host_version->intake.capacity = icap;
        host_version->intake.head = 0;
        host_version->intake.tail = 0;
        cudaMalloc(&host_version->intake.buf,   sizeof(Task) * icap);
        cudaMalloc(&host_version->intake.ready, sizeof(int)  * icap);
        cudaMemset(host_version->intake.buf,   0, sizeof(Task) * icap);
        cudaMemset(host_version->intake.ready, 0, sizeof(int)  * icap);
        wire_ne(host_version->intake, n_rings + 1);

        // Spill ring (Phase 3d overflow target; normal tasks only). Sized to the
        // intake capacity — it is THE overflow store for large-fan-out flows.
        host_version->spill.capacity = icap;
        host_version->spill.head = 0;
        host_version->spill.tail = 0;
        cudaMalloc(&host_version->spill.buf,   sizeof(Task) * icap);
        cudaMalloc(&host_version->spill.ready, sizeof(int)  * icap);
        cudaMemset(host_version->spill.buf,   0, sizeof(Task) * icap);
        cudaMemset(host_version->spill.ready, 0, sizeof(int)  * icap);
        wire_ne(host_version->spill, n_rings);

        // Pending (future-blocked) active/passive ring pair. Sized to intake —
        // pending volume is small (continuations) but a skewed flow could park
        // many at once, so don't undersize. (Phase 4 HolderQueue analogue.)
        host_version->pending_active    = 0;
        host_version->drain_in_progress = 0;
        host_version->pending_progress  = 0;
        for (uint32_t i = 0; i < 2; ++i) {
            host_version->pending[i].capacity = pcap;
            host_version->pending[i].head = 0;
            host_version->pending[i].tail = 0;
            cudaMalloc(&host_version->pending[i].buf,   sizeof(Task) * pcap);
            cudaMalloc(&host_version->pending[i].ready, sizeof(int)  * pcap);
            cudaMemset(host_version->pending[i].buf,   0, sizeof(Task) * pcap);
            cudaMemset(host_version->pending[i].ready, 0, sizeof(int)  * pcap);
        }

        // Wide-for_each desc pool: bump-allocated, re-zeroed here (per flow), never
        // recycled within a launch. Sized generously but tiny (one desc per wide
        // for_each ever submitted in the launch). Exhaustion degrades to the plain
        // class-0 path (still correct).
        host_version->wide_pool_cap  = 8ull * resident_blocks + (pcap >> 6);
        host_version->wide_pool_next = 0;
        cudaMalloc(&host_version->wide_pool, sizeof(WideTaskDesc) * host_version->wide_pool_cap);
        cudaMemset(host_version->wide_pool, 0, sizeof(WideTaskDesc) * host_version->wide_pool_cap);

        // Deferred-free queue: holds every defer_free'd pointer; drained (global_free
        // each) by ws_free_drain_kernel after the megakernel returns. Sized to intake
        // (defer_free volume is per-task scratch, bounded by live tasks).
        host_version->free_queue.capacity = pcap;
        host_version->free_queue.head = 0;
        host_version->free_queue.tail = 0;
        cudaMalloc(&host_version->free_queue.buf,   sizeof(Task) * pcap);
        cudaMalloc(&host_version->free_queue.ready, sizeof(int)  * pcap);
        cudaMemset(host_version->free_queue.buf,   0, sizeof(Task) * pcap);
        cudaMemset(host_version->free_queue.ready, 0, sizeof(int)  * pcap);

        auto* device_version = gpu_error::move_to_device(host_version);
        return device_version;
    }

    // ---- BULK-SYNC-SHAPED COMPAT OVERLOAD -------------------------------------
    // Lets the existing correctness-suite wrappers (which call the bulk-sync
    // Executor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool,
    // slots_per_block [, smem])) construct a WorkStealingExecutor UNCHANGED at the
    // call site (flip via test_executor.h + -DANDES_TEST_WS_BACKEND). The
    // queue/pool-shape args are bulk-sync concepts with no WS meaning; we ignore
    // n_queues and derive WS ring/intake capacities from the total-work proxy
    // (blocks_in_pool * slots_per_block = the bulk-sync pool capacity = an upper
    // bound on peak live tasks), with tasks_per_queue as a floor and caps so the
    // huge (32, 10M, 10k, 1024) calls don't try to cudaMalloc tens of GB.
    __host__ static my_type* generate_on_device(uint32_t /*n_queues*/,
                                                uint32_t tasks_per_queue,
                                                uint64_t blocks_in_pool,
                                                uint64_t slots_per_block,
                                                uint32_t smem_bytes = EXECUTOR_SMEM_SIZE_DEFAULT) {
        uint64_t total = blocks_in_pool * slots_per_block;
        uint64_t work  = (total > (uint64_t)tasks_per_queue) ? total : (uint64_t)tasks_per_queue;
        // The per-SM rings (kRingMax/class) hold the common case cheaply; the
        // GLOBAL intake is the OVERFLOW SPILL target (Phase 3d: submit() spills a
        // full local ring to intake). So intake must hold the workload's PEAK
        // LIVE tasks, not just a small fallback. Size it to `work` (the bulk-sync
        // pool-capacity proxy = an upper bound on live tasks) and cap at 64M
        // entries (~768 MB: 8 B buf + 4 B ready) so the huge (32,1<<21,32768,
        // 1024)=33.5M perf calls get real headroom while a pathological call
        // can't try to cudaMalloc tens of GB. The per-SM ring stays small (the
        // spill handles the excess).
        // Per-SM rings are the FAST PATH (bulk class-homogeneous waves). The spill
        // ring catches only TRUE overflow (single-task-per-wave drain — slow), so
        // keep the per-SM ring big enough that the common large-fan-out flow rarely
        // spills: 64k/class -> 132 SMs * 9 classes * 64k * 12 B ~= 853 MB. The
        // spill+intake rings (sized to the workload, capped 64M ~768 MB EACH)
        // absorb whatever exceeds the per-SM rings without an assert/drop.
        const uint64_t kIntakeMax = 1ull << 26;   // 64M entries (~768 MB)
        const uint64_t kRingMax   = 1ull << 16;   // 64k per (SM,class) ring
        uint64_t intake = next_pow2_u64(work); if (intake > kIntakeMax) intake = kIntakeMax;
        uint64_t ring   = next_pow2_u64(work); if (ring   > kRingMax)   ring   = kRingMax;
        // WS smem floor: the megakernel runs up to ExecutorBlockSize concurrent
        // block_size==1 tasks, EACH on a DISJOINT per-thread slice of
        // smem_bytes/ExecutorBlockSize. The bulk-sync executor instead gives a
        // task the whole block's smem, so a body that ctx.allocate()s more than
        // (smem_bytes/256 - 16) bytes works on bulk-sync but aliases/overflows on
        // WS. Floor smem_bytes so each per-thread slice has a reasonable budget
        // (>=112 usable bytes). Trades static smem / occupancy for parity with the
        // bulk-sync per-task allocation budget. (Callers needing more pass it
        // explicitly via the 5-arg form.)
        const uint32_t ws_smem_floor = ExecutorBlockSize * 128u;  // 128 B/thread
        if (smem_bytes < ws_smem_floor) smem_bytes = ws_smem_floor;
        return generate_native(/*resident_blocks=*/0, ring, intake, smem_bytes);
    }

    __host__ static void free_on_device(my_type* device_version) {
        my_type* host_version = gpu_error::move_to_host(device_version);
        const uint32_t n_rings = host_version->num_sms * WS_N_SIZE_CLASSES;
        // Pull the ring array back to host to free each ring's device buffers.
        WSRing<Task>* host_rings = gpu_error::move_to_host(host_version->sm_queues, n_rings);
        for (uint32_t i = 0; i < n_rings; ++i) {
            cudaFree(host_rings[i].buf);
            cudaFree(host_rings[i].ready);
        }
        cudaFreeHost(host_rings);
        cudaFree(host_version->intake.buf);
        cudaFree(host_version->intake.ready);
        cudaFree(host_version->spill.buf);
        cudaFree(host_version->spill.ready);
        if (host_version->nonempty_words) cudaFree(host_version->nonempty_words);
        cudaFree(host_version->pending[0].buf);
        cudaFree(host_version->pending[0].ready);
        cudaFree(host_version->pending[1].buf);
        cudaFree(host_version->pending[1].ready);
        cudaFree(host_version->wide_pool);
        cudaFree(host_version->free_queue.buf);
        cudaFree(host_version->free_queue.ready);
        cudaFreeHost(host_version);
    }

    /// Host entry: launch the persistent megakernel and block until all work
    /// drains. Same signature + post-drain finalization as Executor::launch_tasks()
    /// so the Flow front-end's result-handle path works unchanged.
    __host__ void launch_tasks() {
        // The megakernel is a single persistent kernel whose per-thread frame is
        // the UNION of the scheduler wave loop + every run path + the inlined
        // task->run template recursion (execute_chain -> createNextTask -> gallatin
        // malloc). That deep chain overflows the default device stack (memcheck:
        // "Stack overflow" in gallatin malloc under createNextTask). The bulk-sync
        // controller stays small because it's a tiny kernel; the megakernel needs a
        // bigger per-thread stack. Raise it before the launch. (Idempotent; restored
        // value persists for the process — fine for a flow-at-a-time driver.)
        // TODO(ws-perf): the real fix is dispatching task->run via run_direct so the
        //   heavy template body isn't inlined into the megakernel frame (design doc
        //   § Occupancy) — this stack bump is the immediate unblock.
        size_t cur = 0;
        cudaDeviceGetLimit(&cur, cudaLimitStackSize);
        // 32 KB/thread default. Overridable via ANDES_WS_STACK_KB for perf
        // experiments: a large per-thread stack forces the driver to reserve a
        // device-occupancy-sized local-memory window and manage it on EVERY
        // megakernel launch, a fixed per-launch latency (the dominant small-flow
        // overhead — see ws_launch_overhead_bench). The run_direct dispatch is the
        // real fix (shrinks the frame so the bump isn't needed).
        size_t want = 32 * 1024;
        if (const char* e = getenv("ANDES_WS_STACK_KB")) { long k = atol(e); if (k > 0) want = (size_t)k * 1024; }
        if (cur < want) cudaDeviceSetLimit(cudaLimitStackSize, want);

        // NOTE: `this` is a DEVICE pointer here (generate_on_device returns the
        // device copy), matching Executor::launch_tasks()'s convention.
        ws_megakernel<my_type><<<resident_blocks_host(), ExecutorBlockSize, smem_bytes_host()>>>(this);

        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("WorkStealingExecutor launch error: %s\n", cudaGetErrorString(err));
        }

#ifdef ANDES_WS_PROFILE
        {
            unsigned long long ii = 0, io = 0, mc = 0, cf = 0, cd = 0, ct = 0, rec = 0;
            cudaMemcpy(&ii, &this->prof_idle_iters,        sizeof(ii), cudaMemcpyDeviceToHost);
            cudaMemcpy(&io, &this->prof_idle_iters_outst,  sizeof(io), cudaMemcpyDeviceToHost);
            cudaMemcpy(&mc, &this->prof_max_block_cycles,  sizeof(mc), cudaMemcpyDeviceToHost);
            cudaMemcpy(&cf, &this->prof_cyc_findwork,      sizeof(cf), cudaMemcpyDeviceToHost);
            cudaMemcpy(&cd, &this->prof_cyc_drain,         sizeof(cd), cudaMemcpyDeviceToHost);
            cudaMemcpy(&ct, &this->prof_cyc_term,          sizeof(ct), cudaMemcpyDeviceToHost);
            cudaMemcpy(&rec,&this->prof_runnable_empty_calls, sizeof(rec), cudaMemcpyDeviceToHost);
            printf("[WS_PROFILE] launch: idle_iters=%llu while_outstanding=%llu max_block_cyc=%llu | "
                   "SUM cyc: findwork=%llu drain=%llu term=%llu | runnable_empty_calls=%llu\n",
                   ii, io, mc, cf, cd, ct, rec);
            unsigned long long z = 0;
            cudaMemcpy(&this->prof_idle_iters,        &z, sizeof(z), cudaMemcpyHostToDevice);
            cudaMemcpy(&this->prof_idle_iters_outst,  &z, sizeof(z), cudaMemcpyHostToDevice);
            cudaMemcpy(&this->prof_max_block_cycles,  &z, sizeof(z), cudaMemcpyHostToDevice);
            cudaMemcpy(&this->prof_cyc_findwork,      &z, sizeof(z), cudaMemcpyHostToDevice);
            cudaMemcpy(&this->prof_cyc_drain,         &z, sizeof(z), cudaMemcpyHostToDevice);
            cudaMemcpy(&this->prof_cyc_term,          &z, sizeof(z), cudaMemcpyHostToDevice);
            cudaMemcpy(&this->prof_runnable_empty_calls, &z, sizeof(z), cudaMemcpyHostToDevice);
        }
#endif

        // End of the WS region: reclaim all defer_free'd scratch in bulk. A small
        // grid global_free()s every entry in the free_queue (no rounds/epochs to
        // honor — the megakernel has fully drained, so everything deferred is now
        // dead). SKIP the whole kernel launch + sync when nothing was deferred —
        // for launch-heavy tiny flows (e.g. a stress loop of small reduces) a
        // second full kernel + cudaDeviceSynchronize per launch_tasks is pure
        // overhead. head is always 0 within a launch, so tail>0 means non-empty.
        unsigned long long fq_tail = 0;
        cudaMemcpy(&fq_tail, &this->free_queue.tail, sizeof(fq_tail), cudaMemcpyDeviceToHost);
        if (fq_tail != 0) {
            ws_free_drain_kernel<my_type><<<resident_blocks_host(), ExecutorBlockSize>>>(this);
            cudaDeviceSynchronize();
            cudaError_t ferr = cudaGetLastError();
            if (ferr != cudaSuccess) {
                printf("WorkStealingExecutor free-drain error: %s\n", cudaGetErrorString(ferr));
            }
        }

        // Mirror Executor::launch_tasks's finalize tail: flip was_skipped=true on
        // any tracked handle whose DeviceFuture the kernel never wrote (so host
        // get()/try_get can distinguish "ran, no terminal reached" from "not yet
        // run"), then clear the tracked set. Required for the Flow front-end's
        // finalize_with_result().get() path.
        ActiveHandleManager::instance().finalize_all();
        ActiveHandleManager::instance().clear();
    }

    // launch_tasks() runs on `this` as a DEVICE pointer, so it cannot read
    // resident_blocks / smem_bytes directly. Read them back from device memory.
    __host__ uint32_t resident_blocks_host() const {
        uint32_t v = 0;
        cudaMemcpy(&v, &this->resident_blocks, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        return v;
    }
    __host__ uint32_t smem_bytes_host() const {
        uint32_t v = 0;
        cudaMemcpy(&v, &this->smem_bytes, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        return v;
    }

    // Max threads-per-task a .load() / for_each spawn may request. On the bulk-sync
    // executor this is bounded by the per-size queue array (2^(n_queues-1)); the WS
    // executor has NO such bound — a task of any n_threads_in_task is handled (wide
    // -> ranged desc + chunked grid-wide drain; small -> within-block grid-stride).
    // Return the "always safe" sentinel the load.cuh check itself documents. (The
    // only hard cap is block_size <= ExecutorBlockSize, which is separate.)
    __host__ uint64_t host_max_threads_per_task() const { return 1ull << 31; }

    // =====================================================================
    // Internal device helpers used by the megakernel (stubs).
    // =====================================================================

    /// Try to find work for a worker resident on SM shard `shard`. PHASE 3a
    /// fetch priority (class 0 only):
    ///   1. local SM ring             (locality — cheap, low contention)
    ///   2. global intake             (drain the overflow/seed frontier)
    ///   3. peer SM rings (steal)     (rotated sweep over all other shards)
    /// Returns nullptr only when this attempt found nothing in ANY source; the
    /// caller then consults termination_reached(). Bulk-claim coalescing is
    /// Phase 3b; this still pops one task at a time.
    __device__ Task find_work(uint32_t shard) {
        // 1. local
        Task t = sm_q(shard, 0)->pop();
        if (t != nullptr) return t;
        // 2. intake — wide-safe: never pop a tagged WIDE desc as a normal task.
        //    (This helper is superseded by find_work_bulk; kept wide-safe so a
        //    future revival can't reintroduce the misaligned-deref TOCTOU.)
        {
            bool gw = false; uint32_t ng = 0;
            unsigned long long ix = intake.claim_one_nonwide(&gw, &ng);
            if (!gw && ng > 0) return intake.read_claimed(ix);
        }
        // 3. steal from peers — rotated start to spread contention.
        for (uint32_t i = 1; i < num_sms; ++i) {
            uint32_t victim = (shard + i) % num_sms;
            t = sm_q(victim, 0)->pop();
            if (t != nullptr) return t;
        }
        return nullptr;
    }

    // Per-class bulk want: how many teams of width 2^cls fit in one block, i.e.
    // how many tasks of that class a single wave can run concurrently.
    __device__ uint32_t want_for_class(uint32_t cls) {
        uint32_t w = ExecutorBlockSize / width_of_class(cls);
        return (w == 0) ? 1u : w;
    }

    /// PHASE 3c bulk fetch: claim a CONTIGUOUS, WIDTH-HOMOGENEOUS run from ONE
    /// size class so the wave configures the whole block to a single team width.
    /// Writes the claimed class to *out_cls. Fetch priority (Q-A: prefer own
    /// width, cross-steal last resort):
    ///   1. local SM ring, HOME class            (locality + preferred width)
    ///   2. local SM ring, OTHER classes         (drain own SM fully)
    ///   3. global intake (1 task; class from the task itself)
    ///   4. peer SM rings, HOME class (steal-half) (same width, cross-SM)
    ///   5. peer SM rings, OTHER classes (steal)   (last resort — reconfigures)
    /// Each claim's `want` is sized to the class (teams_per_block for that width).
    /// Returns the WSRing claimed from (read each slot via read_claimed(base+k)),
    /// or nullptr with *n==0 if no source had work this attempt.
    __device__ WSRing<Task>* find_work_bulk(uint32_t shard, uint32_t home_class,
                                            unsigned long long* base, uint32_t* n,
                                            uint32_t* out_cls) {
        // Mark a successful claim of `cnt` tasks as IN-FLIGHT before returning, so
        // the pending drain's quiescence gate (running_tasks==0) can't fire while
        // this block is about to run them. The claiming thread bumps running_tasks
        // immediately after the ring head advanced (same thread, fenced) and before
        // it can go idle; the run phase decrements one per task after run().
        auto mark_running = [&](uint32_t cnt) {
            atomicAdd((unsigned long long*)&running_tasks, (unsigned long long)cnt);
            __threadfence();
        };
        WSRing<Task>* r;
        // 1. local home class
        r = sm_q(shard, home_class);
        *base = r->bulk_claim(want_for_class(home_class), n);
        if (*n > 0) { mark_running(*n); *out_cls = home_class; return r; }
        // 2. local other classes
        for (uint32_t c = 0; c < WS_N_SIZE_CLASSES; ++c) {
            if (c == home_class) continue;
            r = sm_q(shard, c);
            *base = r->bulk_claim(want_for_class(c), n);
            if (*n > 0) { mark_running(*n); *out_cls = c; return r; }
        }
        // 2.5 spill — Phase 3d overflow ring (normal tasks only, no wide descs).
        //     Claim ONE task; its block_size defines the wave's class (same single-
        //     task sentinel path as intake). No wide-tag ambiguity here, so a plain
        //     bulk_claim is safe. Drained before intake so overflowed runnable work
        //     is preferred over the (rarer) intake seed/wide frontier.
        {
            unsigned long long sbase = spill.bulk_claim(1u, n);
            if (*n > 0) {
                mark_running(*n);
                *base = sbase;
                *out_cls = WS_N_SIZE_CLASSES;   // sentinel: derive width from task
                return &spill;
            }
        }
        // 3. intake — claim ONE task; its block_size defines the wave's class.
        //    (Intake holds mixed sizes; claiming 1 keeps the wave homogeneous.
        //    3d will size-bucket the intake drain.) SKIP if the head is a WIDE
        //    ranged entry — those are head-of-line and consumed only by the
        //    leader's peek path (state==3); bulk_claim'ing one as a normal task
        //    would reinterpret a tagged desc pointer as a GpuTaskBase*.
        // Atomic claim-if-not-wide closes the old peek_head()-then-bulk_claim(1)
        // TOCTOU: between a separate peek (deciding non-wide) and the claim, another
        // block could advance the head onto a tagged WIDE desc, which the sentinel
        // run path would then deref as a GpuTaskBase* (task->block_size) at an odd
        // address -> misaligned access. claim_one_nonwide checks the tag and
        // advances head in one CAS, so the returned index is always a NORMAL task.
        bool intake_got_wide = false;
        unsigned long long ibase = intake.claim_one_nonwide(&intake_got_wide, n);
        if (!intake_got_wide && *n > 0) {
            // Claimed a NORMAL intake entry (seed/spilled). Its block_size defines
            // the wave's class; the run phase reads it via read_claimed and derives
            // the width (sentinel cls below). Guaranteed not a tagged WIDE desc.
            mark_running(*n);
            *base = ibase;
            *out_cls = WS_N_SIZE_CLASSES;  // sentinel: derive width from task
            return &intake;
        }
        // intake_got_wide: a WIDE ranged desc is head-of-line — leave it for the
        // leader's peek-head/state==3 chunk drain; fall through to peer-stealing.
        //
        // NON-EMPTY BITMAP SHORT-CIRCUIT (perf): if the summary word is 0, EVERY
        // ring is empty — skip the O(num_sms*classes) peer-steal sweep below (the
        // ~1180 contended head/tail probes the profiler fingered as the dominant
        // ~2.5ms/launch cost). SAFE as a hint, NOT a correctness gate: a task in
        // the brief publish->set-bit window is still run by its OWN block (local
        // fetch above is ungated) and outstanding_tasks>0 prevents termination, so
        // the worst case is a one-iteration delay finding STEALABLE work — never
        // lost work, never a wrong result. (runnable_empty / the drain quiescence
        // gate is deliberately NOT gated on the bitmap — see its real scan.)
        const unsigned long long summ = ne_summary_load();
        if (summ == 0ull) { *n = 0; return nullptr; }

        // 4. BITMAP-GUIDED peer steal (successor search over the non-empty bitmap,
        // wrapping, from a per-block rotated start). Replaces the O(num_sms*classes)
        // linear sweep that re-scanned all ~1180 rings on EVERY block to find one
        // task (the rb>1 'findwork=400M' cost): when summary!=0 (typically a single
        // queued task, e.g. a freshly-drained reduce EXTRACT), walk only the SET
        // bits to land on the non-empty ring directly. The per-block rotated start
        // spreads blocks across distinct victims instead of all converging on
        // shard+1 (your 'weird grouping'). Hint-only: a stale/missed bit just means
        // this block doesn't steal this iteration (owner runs it; outstanding>0
        // blocks termination) — never lost work / wrong result.
        const uint32_t nw = nonempty_nwords;
        if (nw == 0) {
            // bitmap disabled (>4096 rings) — fall back to the linear sweep.
            for (uint32_t i = 1; i < num_sms; ++i) {
                uint32_t victim = (shard + i) % num_sms;
                for (uint32_t c = 0; c < WS_N_SIZE_CLASSES; ++c) {
                    uint32_t w = want_for_class(c);
                    r = sm_q(victim, c);
                    *base = r->bulk_steal((w > 1u) ? (w >> 1) : 1u, n);
                    if (*n > 0) { mark_running(*n); *out_cls = c; return r; }
                }
            }
            *n = 0; return nullptr;
        }
        const unsigned long long n_rings = (unsigned long long)num_sms * WS_N_SIZE_CLASSES;
        // Randomize the search start PER ATTEMPT (clock64) mixed with a hashed
        // blockIdx. blockIdx-only aliased (blocks ≡ mod nw all started on the same
        // word -> grouping); clock64 alone aliases co-resident blocks (shared per-SM
        // clock). Mixing both decorrelates siblings AND varies per search, so
        // stealers spread across victims instead of converging. Still scans all nw
        // words (wrapping) -> coverage unchanged, only the start order differs.
        const uint32_t w0 = (uint32_t)(((unsigned long long)clock64()
                                        + (unsigned long long)blockIdx.x * 2654435761ull) % nw);
        for (uint32_t wi = 0; wi < nw; ++wi) {
            uint32_t w = w0 + wi; if (w >= nw) w -= nw;
            if (((summ >> w) & 1ull) == 0ull) continue;             // word empty (summary hint)
            unsigned long long word = *(volatile unsigned long long*)&nonempty_words[w];
            while (word != 0ull) {
                int b = __ffsll((long long)word) - 1;               // lowest set bit (0..63)
                word &= (word - 1ull);                              // clear it (iterate set bits)
                unsigned long long ri = (unsigned long long)w * 64ull + (unsigned)b;
                if (ri >= n_rings) continue;                        // spill/intake handled earlier
                uint32_t c = (uint32_t)(ri % WS_N_SIZE_CLASSES);
                uint32_t wnt = want_for_class(c);
                WSRing<Task>* rr = &sm_queues[ri];
                *base = rr->bulk_steal((wnt > 1u) ? (wnt >> 1) : 1u, n);
                if (*n > 0) { mark_running(*n); *out_cls = c; return rr; }
                // stale-set bit (ring actually empty): bulk_steal's empty path
                // already cleared it via ne_clear_if_empty; keep scanning.
            }
        }
        *n = 0;
        return nullptr;
    }

    /// Has the whole flow terminated? See design doc § Termination. The
    /// AUTHORITY is outstanding_tasks == 0 (decremented strictly AFTER a task's
    /// children are published). A worker that finds no work calls this; it
    /// returns true only when no work can ever appear again.
    ///
    /// Race it closes (declare-too-early): a worker sees the ring empty, but a
    /// peer is mid-run and about to publish children. Because submit() bumps
    /// outstanding BEFORE publishing and the runner decrements only AFTER all
    /// its children are published, outstanding > 0 whenever any task is in
    /// flight OR queued. So this returns done ⇔ outstanding == 0.
    ///
    /// Called PER LOGICAL WORKER (a sub-block lane group's leader), not per
    /// block — workers exit independently. `idle_workers` is now counted in
    /// units of logical workers; it is a cheap gate only (correctness rests on
    /// outstanding alone), so each worker leader spinning on outstanding == 0
    /// directly is sufficient. We still announce idle / re-read to document the
    /// protocol shape and keep idle_workers meaningful for stats.
    __device__ bool termination_reached() {
        // Announce idle, THEN re-read outstanding (re-read after announce avoids
        // the symmetric declare-too-early race — design doc § double-check).
        atomicAdd(&idle_workers, 1);
        __threadfence();
        unsigned long long out = atomicAdd((unsigned long long*)&outstanding_tasks, 0ull);
        if (out == 0ull) {
            // Truly done: every task ran and decremented; nothing can republish.
            return true;
        }
        // Work still outstanding — back out of idle and keep spinning/stealing.
        atomicSub(&idle_workers, 1);
        return false;
    }

    // Observably-empty check across ALL runnable sources (per-SM size queues +
    // intake). Used by the drain trigger: only drain pending when no runnable
    // task could still be feeding a reducer (the persistent-megakernel analogue
    // of bulk-sync's "drain holder queue only once live_kernel_launches==0").
    __device__ bool runnable_empty() {
#ifdef ANDES_WS_PROFILE
        if (threadIdx.x == 0) atomicAdd(&prof_runnable_empty_calls, 1ull);
#endif
        for (uint32_t s = 0; s < num_sms; ++s)
            for (uint32_t c = 0; c < WS_N_SIZE_CLASSES; ++c)
                if (!sm_q(s, c)->observed_empty()) return false;
        if (!spill.observed_empty()) return false;
        return intake.observed_empty();
    }

    /// PENDING DRAIN (HolderQueue analogue) — called leader-only when a worker's
    /// runnable fetch came up empty. CAS-elects a single coordinator; that block
    /// swaps the active/passive pending pair then classifies the snapshot:
    ///   ready && !skipped  -> push to runnable sm_q (no outstanding change; the
    ///                         normal post-run decrement releases it when it runs)
    ///   ready &&  skipped  -> cancel_chain + free + outstanding-- (never runs)
    ///   !ready             -> requeue into the now-active pending ring
    /// A full pass that submits/cancels NOTHING (every remaining task permanently
    /// blocked) fires the skip-cancel CLOSE pass — the deadlock-breaker. Returns
    /// true if it did any work (caller should re-loop rather than terminate).
    __device__ bool drain_pending(uint32_t shard) {
        // Only drain at true QUIESCENCE of the runnable frontier: rings empty AND
        // no task mid-run. A just-popped contributor task is still accumulating
        // into its reducer even though the rings look empty, so an EXTRACT popped
        // now would read a partial result — gate on running_tasks==0 too.
        // CHEAP quiescence PRE-FILTER (O(1) vs runnable_empty's O(num_rings) scan
        // that dominated the per-launch spin — every idle block ran it every
        // iteration). Every outstanding task is in exactly one of {runnable ring,
        // running, pending}, so outstanding == #pending  <=>  runnable==0 &&
        // running==0; and outstanding >= #pending always, so a strict inequality
        // means runnable/running work remains -> bail without scanning. This is
        // ONLY a filter: the elected coordinator below still does the authoritative
        // runnable_empty()+running_tasks==0 recheck before actually draining, so a
        // transient mis-read here can never cause an early/incorrect drain.
        {
            // RELAXED volatile loads, NOT atomicAdd(,0): a filter doesn't need RMW,
            // and atomic-RMW reads of the single hot outstanding_tasks counter by
            // every idle block SERIALIZE (the regression we measured). Plain loads
            // broadcast from L2. A slightly-stale read is fine — the coordinator's
            // authoritative recheck below is what actually gates the drain.
            unsigned long long out = *(volatile unsigned long long*)&outstanding_tasks;
            uint32_t pa = *(volatile uint32_t*)&pending_active;
            unsigned long long ph = *(volatile unsigned long long*)&pending[pa].head;
            unsigned long long pt = *(volatile unsigned long long*)&pending[pa].tail;
            if (out != (pt - ph)) return false;   // runnable/running nonempty — cheap bail
        }
        // Single-coordinator election (lock-free; losers back off + retry).
        if (atomicCAS(&drain_in_progress, 0u, 1u) != 0u) return false;
        // AUTHORITATIVE quiescence recheck (coordinator only — no contention, so
        // EXACT atomic reads here, unlike the relaxed pre-filter). outstanding ==
        // #pending is conservative-safe: outstanding is incremented in submit()
        // BEFORE a task is claimable and decremented only AFTER it runs, so it
        // counts runnable + running + in-transit + pending; equality with #pending
        // means all of {runnable, running, in-transit} are zero — i.e. no
        // contributor can still feed a reducer. This subsumes the old
        // runnable_empty()+running_tasks==0 with NO O(num_rings) scan. A task
        // claimed between the pre-filter and the CAS bumps outstanding>pending here
        // -> we back out (same protection the old recheck gave).
        {
            unsigned long long out = atomicAdd((unsigned long long*)&outstanding_tasks, 0ull);
            uint32_t pa2 = atomicAdd(&pending_active, 0u);
            unsigned long long ph2 = atomicAdd((unsigned long long*)&pending[pa2].head, 0ull);
            unsigned long long pt2 = atomicAdd((unsigned long long*)&pending[pa2].tail, 0ull);
            if (out != (pt2 - ph2)) { atomicExch(&drain_in_progress, 0u); return false; }
        }

        uint32_t active = atomicAdd(&pending_active, 0u);
        WSRing<Task>* snap = &pending[active];
        unsigned long long h = atomicAdd((unsigned long long*)&snap->head, 0ull);
        unsigned long long t = atomicAdd((unsigned long long*)&snap->tail, 0ull);
        if (h >= t) {                       // pending empty — nothing to do
            atomicExch(&drain_in_progress, 0u);
            return false;
        }

        // Swap FIRST: new defers (e.g. a contributor finishing mid-drain that
        // spawns work) land in the fresh ring, not the snapshot we're draining.
        uint32_t new_active = active ^ 1u;
        atomicExch(&pending_active, new_active);
        __threadfence();
        WSRing<Task>* fresh = &pending[new_active];

        bool made_progress = false;
        // Drain the snapshot serially (pending volume is small).
        for (;;) {
            Task task = snap->pop();
            if (task == nullptr) break;     // snapshot drained
#ifdef WS_TRACE
            printf("[WS drain] task=%p ready=%d skipped=%d\n",
                   (void*)task, (int)task->ready(), (int)task->any_input_skipped());
#endif
            if (task->ready()) {
                if (task->any_input_skipped()) {
                    task->cancel_chain();
                    if (!task->is_embedded) global_free((void*)task);
                    atomicAdd(&outstanding_tasks, (unsigned long long)(-1));
                } else {
                    // Move to runnable. Already counted in outstanding (defer
                    // bumped it) — push directly, do NOT go through submit()
                    // (which would double-count). Spill to intake on a full ring
                    // (Phase 3d) — dropping it would leak the outstanding count
                    // and hang termination.
                    if (!sm_q(shard, size_class(task->block_size))->push(task)) {
                        bool ok = spill.push(task);
                        andes_assert(ok, "WS drain: runnable ring + spill full\n");
                        (void)ok;
                    }
                }
                made_progress = true;
            } else {
                fresh->push(task);          // still blocked — requeue
            }
        }

        if (!made_progress) {
            // Zero-progress: every remaining pending task is permanently blocked.
            // CLOSE pass — cancel each (propagates future skip) so the flow can
            // terminate instead of hanging (= close_holder_queue).
            for (;;) {
                Task task = fresh->pop();
                if (task == nullptr) break;
                task->cancel_chain();
                if (!task->is_embedded) global_free((void*)task);
                atomicAdd(&outstanding_tasks, (unsigned long long)(-1));
            }
        }
        __threadfence();
        atomicExch(&drain_in_progress, 0u);
        return made_progress;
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
// Run one block_size==1 task on a SINGLE physical thread (the wave-loop run unit
// for class 0). bs==1 -> the task body sees logical_tid grid-strided over
// n_threads_in_task and block_id==0; no cooperative tile / barrier is involved.
// The smem allocator is a per-thread handle over a disjoint slice (no header
// race: each thread inits and uses its own slice). Returns after the task ran;
// the caller retires (destroy/free/outstanding--).
// ---------------------------------------------------------------------------
template <typename Task>
__device__ __forceinline__ void ws_run_bs1_task(Task task, uint32_t* thread_smem,
                                                 uint32_t thread_smem_bytes) {
    // Per-thread smem allocator handle (single-thread, no sync needed).
    thread_smem[0] = 16;                       // bump pointer (after 16B header)
    thread_smem[1] = thread_smem_bytes;        // capacity
    smem_allocator allocator(smem_allocator_null);
    allocator.memory = thread_smem;

    const uint64_t n_logical = task->n_threads_in_task;
    for (uint64_t logical_tid = 0; logical_tid < n_logical; ++logical_tid) {
        task->run(allocator, /*epoch_token=*/0, logical_tid, /*block_id=*/0);
    }
}

// ---------------------------------------------------------------------------
// Run one block_size==BS task on a TEAM of BS contiguous, BS-aligned threads
// (the wave-loop run unit for classes 1..8). All BS threads co-execute the body
// with matching block_id (== threadIdx.x % BS == this team's tile.thread_rank()),
// stepping logical_tid in lockstep. The body synchronizes via its own
// cg::tiled_partition<BS>(this_thread_block()) — a self-contained sync domain
// (sub-warp __syncwarp for BS<=32; an independent sub-block barrier for BS in
// {64,128,256}, GPU-proven by ws_named_barrier_probe). The block-wide barriers
// live only at WAVE boundaries, never here.
//
// smem: the team shares one disjoint slice; only block_id 0 writes the 16-byte
// header, then a tile.sync() publishes it (warp/named-barrier scoped, NOT
// __syncthreads). All BS threads independently read the SAME task pointer from
// the ring slot (read_claimed spins on the ready flag + reads buf; BS redundant
// reads of one value, atomicExch-to-0 by all is idempotent). Retire is done by
// the caller (block_id 0 only).
// ---------------------------------------------------------------------------
template <typename Task>
__device__ __forceinline__ void ws_run_team_task(Task task, uint32_t bs,
                                                  uint32_t block_id,
                                                  uint32_t* team_smem,
                                                  uint32_t team_smem_bytes) {
    // Per-team smem header: block_id 0 writes, then the body's first tile.sync()
    // (inside run) orders it. To be safe against a body that allocates before
    // its first sync, publish via a fence + the team's tile sync here. We don't
    // have a generic BS-templated tile at this layer, so use __threadfence_block
    // + a sub-group sync appropriate to bs: __syncwarp for bs<=32, else rely on
    // the body's own tiled_partition<BS>().sync() (the body always syncs before
    // using shared scratch). For the common case (no smem alloc, e.g. tile
    // reduce) the header is never read. Initialize unconditionally; the handle
    // adoption is per-thread and cheap.
    if (block_id == 0) {
        team_smem[0] = 16;
        team_smem[1] = team_smem_bytes;
    }
    // Order the header write before any lane reads it. For bs<=32 the team is
    // within one warp -> __syncwarp over the team's lane mask suffices. For
    // bs>32 we fence at block scope; the body's own tiled_partition<BS>().sync()
    // (which every multi-block_id body issues before touching shared scratch)
    // provides the cross-warp ordering.
    __threadfence_block();
    if (bs <= 32) {
        // team lanes are contiguous & bs-aligned within the warp
        uint32_t lane0 = (threadIdx.x % warpSize) & ~(bs - 1);
        uint32_t mask  = (bs == 32) ? 0xFFFFFFFFu : (((1u << bs) - 1u) << lane0);
        __syncwarp(mask);
    }
    smem_allocator allocator(smem_allocator_null);
    allocator.memory = team_smem;

    const uint64_t n_logical = task->n_threads_in_task;
    for (uint64_t logical_tid = 0; logical_tid < n_logical; ++logical_tid) {
        task->run(allocator, /*epoch_token=*/0, logical_tid, block_id);
    }
}

// ---------------------------------------------------------------------------
// Multi-warp full-batch run for class bs in {64,128,256}, templated on BS so the
// cooperative tile is compile-time. PHASE 3c-multiwarp.
//
// GPU probes (ws_partial_tile_probe) established the rule: a multi-warp
// cg::tiled_partition<BS>(this_thread_block()) is a BLOCK-LEVEL collective whose
// CONSTRUCTION must be reached by every block thread; after construction each
// BS-tile's .sync() is INDEPENDENT (counts may differ across tiles). So a batch
// of teams = BLK/BS tasks is correct iff EVERY tile is "active" through the
// construction — even an idle (padding) tile must construct the partition.
//
// This runner processes the claimed run `teams` tasks at a time. For a full
// batch every tile runs a real task. For the FINAL partial batch (fewer than
// `teams` real tasks), idle tiles construct the partition via a no-op sentinel
// body (ws_mw_construct_pad<BS>) so the block-collective construction is uniform;
// the real tiles then run their bodies and sync independently.
//
// Each thread: my_team = threadIdx.x / BS, block_id = threadIdx.x % BS. All BLK
// threads loop the SAME number of outer iterations (ceil(n/teams)), so the wave
// __syncthreads() are uniform. The team leader (block_id 0) reads + broadcasts
// the task pointer via s_team_ptr[my_team]; retire is leader-only.
// ---------------------------------------------------------------------------
template <uint32_t BS>
__device__ __forceinline__ void ws_mw_construct_pad() {
    // Idle (padding) tile: satisfy the block-collective tile CONSTRUCTION that
    // the real tiles' bodies perform, without running any task. No .sync() — the
    // probe (v4) confirmed construct-without-sync on idle tiles is clean.
    (void)cooperative_groups::tiled_partition<BS>(cooperative_groups::this_thread_block());
}

// Full-batch multi-warp runner for one wave of class width BS in {64,128,256}.
// teams = BLK/BS tiles per block. Processes the claimed run [base, base+n) in
// batches of `teams`, every tile active each batch (real task or construct-pad),
// so the body's block-collective tiled_partition<BS> construction is uniform.
template <uint32_t BS, typename Executor>
__device__ __forceinline__ void ws_run_mw_class(Executor* ws, WSRing<typename Executor::TaskType>* ring,
                                                 unsigned long long base, uint32_t n,
                                                 unsigned long long* s_team_ptr,
                                                 uint32_t* smem) {
    using Task = typename Executor::TaskType;
    constexpr uint32_t BLK   = Executor::ExecutorBlockSize;
    constexpr uint32_t teams = BLK / BS;
    const uint32_t my_team   = threadIdx.x / BS;     // 0..teams-1
    const uint32_t block_id  = threadIdx.x % BS;     // tile.thread_rank()
    const uint32_t tsb       = ws->smem_bytes / teams;
    const uint32_t tsw       = tsb / (uint32_t)sizeof(uint32_t);
    uint32_t* const team_smem = &smem[my_team * tsw];

    for (uint32_t kb = 0; kb < n; kb += teams) {
        const uint32_t k = kb + my_team;             // this team's slot this batch
        if (block_id == 0)
            s_team_ptr[my_team] = (k < n)
                ? (unsigned long long)ring->read_claimed(base + k) : 0ull;
        __syncthreads();                             // publish ptrs (uniform trip count)
        Task task = (Task)s_team_ptr[my_team];
        if (task != nullptr) {
            // Real team: body constructs tiled_partition<BS> + syncs.
            ws_run_team_task(task, BS, block_id, team_smem, tsb);
        } else {
            // Padding team (final partial batch): construct the partition so the
            // block-collective construction is uniform across ALL tiles; no sync.
            ws_mw_construct_pad<BS>();
        }
        __syncthreads();                             // all tiles done before retire
        if (task != nullptr && block_id == 0) {
            __threadfence();
            task->destroy();
            global_free((void*)task);
            atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
            atomicAdd(&ws->running_tasks,     (unsigned long long)(-1));
        }
        __syncthreads();                             // order retire before next ptr write
    }
}

// ---------------------------------------------------------------------------
// Persistent work-stealing megakernel — PHASE 3c SIZE-CLASS WAVE LOOP.
//
// Topology (Phases 1-3b): one persistent grid; work lives in per-SM sharded
// WSRings, ONE per exact power-of-two block_size (size class), plus a global
// intake; outstanding_tasks is the termination authority. Each wave:
//
//   (1) leader bulk-claims a WIDTH-HOMOGENEOUS run from ONE size class (its home
//       class first, then other local classes, intake, then peer steal) in one
//       atomic — find_work_bulk reports the class (out_cls).
//   (2) __syncthreads() #1 publishes (ring, base, count, class, state).
//   (3) CONFIGURE + RUN: geometry is the class width bs = 2^cls:
//         cls 0 (bs==1)     -> one task per physical thread (ws_run_bs1_task)
//         cls 1..8 (bs>1)   -> teams of bs contiguous, bs-aligned threads; each
//                              team grid-strides the run, runs the body on a
//                              cg::tiled_partition<bs>(this_thread_block()) tile
//                              (sub-warp __syncwarp for bs<=32; independent
//                              sub-block barrier for bs in {64,128,256}, proven
//                              by ws_named_barrier_probe). ws_run_team_task.
//         intake sentinel   -> a single claimed task; derive bs from the task,
//                              run it on the first bs threads as one team.
//   (4) __syncthreads() #2 re-converges before the next wave.
//
// WHY THE BLOCK BARRIERS ARE LEGAL: they sit at WAVE BOUNDARIES, never inside a
// task body. Because a wave drains ONE size class, the whole block configures to
// ONE team width — width-homogeneous — so task bodies sync only within their own
// bs-team (warp- or named-barrier-scoped), never block-wide. The no-block-sync-
// inside-runs property (Increments 1/2a) is preserved across all classes.
//
// TODO(ws-3d): global intake spill on local-ring overflow (billion-scale);
//   size-bucket the intake drain so it too can bulk-claim homogeneously.
// ---------------------------------------------------------------------------
template <typename Executor>
__global__ void ws_megakernel(Executor* ws) {
    using Task = typename Executor::TaskType;
    constexpr uint32_t BLK = Executor::ExecutorBlockSize;
    constexpr uint32_t N_CLS = Executor::WS_N_SIZE_CLASSES;

    extern __shared__ uint32_t smem[];

    // SM shard this block drains/steals against (blockIdx.x % num_sms; %smid
    // behind WS_SHARD_BY_SMID).
#ifdef WS_SHARD_BY_SMID
    uint32_t smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
    const uint32_t shard = smid_ % ws->num_sms;
#else
    const uint32_t shard = (uint32_t)(blockIdx.x % ws->num_sms);
#endif
    // Home size class: round-robin by blockIdx.x so every SM has blocks covering
    // every class (prefer-own-width fetch; cross-class steal is last resort).
    const uint32_t home_class = blockIdx.x % N_CLS;

#ifdef ANDES_WS_PROFILE
    unsigned long long t_start = (threadIdx.x == 0) ? (unsigned long long)clock64() : 0ull;
#endif

    // Wave-shared control: leader publishes the claim to the whole block.
    __shared__ unsigned long long s_base;
    __shared__ uint32_t           s_count;
    __shared__ uint32_t           s_cls;
    __shared__ int                s_state;   // 0=empty,1=have work,2=terminate,3=wide chunk
    __shared__ WSRing<Task>*      s_ring;
    // Per-team task pointer broadcast (cls>=1 waves): team leader reads the slot
    // once, publishes here; the team reads it after __syncthreads(). Indexed by
    // my_team; max teams in a block is BLK/2 (smallest multi-thread class bs=2).
    __shared__ unsigned long long s_team_ptr[BLK / 2];
    // Wide-for_each chunk broadcast (state==3): the leader peeked a ranged intake
    // head and claimed a chunk; the whole block grid-strides [s_wcb, s_wcb+s_wg).
    __shared__ WideTaskDesc*      s_wdesc;
    __shared__ unsigned long long s_wcb;   // chunk base
    __shared__ uint32_t           s_wg;    // chunk length (<= WS_WIDE_CHUNK)

    // Idle backoff (ns): grows on consecutive empty iterations, resets when work
    // is found. The fixed 64ns barely throttled the now-O(1) idle loop, so all
    // resident blocks spun tightly and CONTENDED on the shared drain-coordination
    // atomics during the finalize handshake (the rb>1 regression). Bounded so the
    // post-drain EXTRACT pickup latency stays small.
    uint32_t idle_backoff = 64u;
    for (;;) {
        // ---- (1) FETCH PHASE (leader only) ----
        if (threadIdx.x == 0) {
            s_state = -1;
            // (1a) PEEK the global intake head for a wide ranged entry FIRST. A
            // ranged entry is head-of-line: peek it (don't advance head), claim a
            // CHUNK off its cursor, and leave it for other blocks to peek too.
            unsigned long long hidx;
            GpuTaskBase* he = ws->intake.peek_head(&hidx);
            if (he == WS_RANGE_GONE) {
                s_state = 0;                            // head moved; re-loop
            } else if (he != nullptr && ws_is_wide(he)) {
                WideTaskDesc* d = ws_untag(he);
                unsigned long long cb = atomicAdd(&d->next_chunk, (unsigned long long)WS_WIDE_CHUNK);
                if (cb < d->n) {
                    unsigned long long rem = d->n - cb;
                    uint32_t g = (rem < (unsigned long long)WS_WIDE_CHUNK) ? (uint32_t)rem : WS_WIDE_CHUNK;
                    // One in-flight token per chunk body (keeps the EXTRACT-drain
                    // quiescence gate closed until the last chunk's run + ran++).
                    atomicAdd((unsigned long long*)&ws->running_tasks, 1ull);
                    __threadfence();
                    s_wdesc = d; s_wcb = cb; s_wg = g; s_state = 3;
                } else {
                    // cursor exhausted: one CAS-winner consumes the head slot.
                    ws->intake.advance_past(hidx);
                    s_state = 0;
                }
            }
            // (1b) No wide work: normal width-homogeneous bulk claim.
            if (s_state == -1) {
                unsigned long long base = 0; uint32_t n = 0, cls = 0;
#ifdef ANDES_WS_PROFILE
                unsigned long long _c0 = (unsigned long long)clock64();
#endif
                WSRing<Task>* r = ws->find_work_bulk(shard, home_class, &base, &n, &cls);
#ifdef ANDES_WS_PROFILE
                atomicAdd(&ws->prof_cyc_findwork, (unsigned long long)clock64() - _c0);
#endif
                if (n > 0) {
                    s_ring = r; s_base = base; s_count = n; s_cls = cls; s_state = 1;
                } else {
                    // Runnable fetch empty: try to drain the PENDING store, then
                    // decide termination (outstanding==0 is the authority).
#ifdef ANDES_WS_PROFILE
                    unsigned long long _c2 = (unsigned long long)clock64();
#endif
                    ws->drain_pending(shard);
#ifdef ANDES_WS_PROFILE
                    unsigned long long _c3 = (unsigned long long)clock64();
                    atomicAdd(&ws->prof_cyc_drain, _c3 - _c2);
#endif
                    s_state = ws->termination_reached() ? 2 : 0;
#ifdef ANDES_WS_PROFILE
                    atomicAdd(&ws->prof_cyc_term, (unsigned long long)clock64() - _c3);
                    if (s_state == 0) {  // idle (not terminating) — count + classify
                        atomicAdd(&ws->prof_idle_iters, 1ull);
                        if (atomicAdd((unsigned long long*)&ws->outstanding_tasks, 0ull) > 0ull)
                            atomicAdd(&ws->prof_idle_iters_outst, 1ull);
                    }
#endif
                }
            }
        }
        // ---- (2) WAVE BARRIER #1: publish the claim/geometry to the block ----
        __syncthreads();

        int state = s_state;
        if (state == 2) break;                 // all work drained — whole block exits (uniform)
        if (state != 0) idle_backoff = 64u;    // found work -> reset backoff

        if (state == 1) {
            WSRing<Task>* ring = s_ring;
            const unsigned long long base = s_base;
            const uint32_t n = s_count;
            const uint32_t cls = s_cls;

            // Determine team width for this wave. For a real size class the width
            // is fixed (2^cls). For the intake sentinel (cls == N_CLS) the run is
            // a single task whose bs we read from the task itself.
            if (cls == 0) {
                // ---- Class 0: bs==1, one task per physical thread ----
                const uint32_t tsb = ws->smem_bytes / BLK;
                const uint32_t tsw = tsb / (uint32_t)sizeof(uint32_t);
                for (uint32_t k = threadIdx.x; k < n; k += BLK) {
                    Task task = ring->read_claimed(base + k);
                    // READINESS GATE: a future-blocked task must NOT run — move it
                    // to the PENDING store (not re-pushed to the runnable ring, so
                    // it isn't busy-polled). It stays counted in outstanding; we
                    // release its in-flight count here since it won't run now.
                    if (!task->ready()) {
                        ws->pending[atomicAdd(&ws->pending_active, 0u)].push(task);
                        atomicAdd(&ws->running_tasks, (unsigned long long)(-1));
                        continue;
                    }
                    ws_run_bs1_task(task, &smem[threadIdx.x * tsw], tsb);
                    __threadfence();
                    task->destroy();
                    global_free((void*)task);
                    atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
                    atomicAdd(&ws->running_tasks,    (unsigned long long)(-1));
                }
            } else if (cls < N_CLS && Executor::width_of_class(cls) <= WS_WORKER_WIDTH) {
                // ---- Sub-warp classes (bs in {2..32}): packed sub-warp tiles ----
                // The body's get_block_team() lowers to __syncwarp(team_mask) —
                // warp-scoped, independent per sub-warp group, immune to sibling
                // non-participation. So a team that draws no slot in the last
                // partial batch can safely skip the body (guarded by task != null);
                // the wave __syncthreads() bracketing the broadcast is uniform.
                const uint32_t bs            = Executor::width_of_class(cls);
                const uint32_t teams         = BLK / bs;           // teams per block
                const uint32_t my_team       = threadIdx.x / bs;   // 0..teams-1
                const uint32_t block_id      = threadIdx.x % bs;   // tile.thread_rank()
                const uint32_t team_smem_b   = ws->smem_bytes / teams;
                const uint32_t team_smem_w   = team_smem_b / (uint32_t)sizeof(uint32_t);
                uint32_t* const team_smem    = &smem[my_team * team_smem_w];
                for (uint32_t kb = 0; kb < n; kb += teams) {
                    const uint32_t k = kb + my_team;              // this team's slot
                    if (block_id == 0)
                        s_team_ptr[my_team] = (k < n)
                            ? (unsigned long long)ring->read_claimed(base + k) : 0ull;
                    __syncthreads();                              // publish ptrs (uniform trip count)
                    Task task = (Task)s_team_ptr[my_team];
                    if (task != nullptr) {
                        ws_run_team_task(task, bs, block_id, team_smem, team_smem_b);
                        if (block_id == 0) {
                            __threadfence();
                            task->destroy();
                            global_free((void*)task);
                            atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
                            atomicAdd(&ws->running_tasks,     (unsigned long long)(-1));
                        }
                    }
                    __syncthreads();                              // re-converge before next ptr write
                }
            } else if (cls < N_CLS) {
                // ---- Multi-warp classes (bs in {64,128,256}): FULL-BATCH teams ----
                // teams = BLK/bs tiles run concurrently; every tile constructs the
                // block-collective cg::tiled_partition<bs>(this_thread_block()) each
                // batch (real task body, or a construct-pad for idle tiles in the
                // final partial batch) so construction is uniform — the rule the
                // GPU probes pinned down. Templated on bs for the compile-time tile.
                const uint32_t bs = Executor::width_of_class(cls);
                switch (bs) {
                    case 64:  ws_run_mw_class<64> (ws, ring, base, n, s_team_ptr, smem); break;
                    case 128: ws_run_mw_class<128>(ws, ring, base, n, s_team_ptr, smem); break;
                    case 256: ws_run_mw_class<256>(ws, ring, base, n, s_team_ptr, smem); break;
                    default:  andes_assert(false, "ws: unexpected multi-warp bs=", bs, "\n");
                }
            } else {
                // ---- Intake sentinel: a single claimed task; derive bs from it.
                // bs<=32 -> warp-scoped (first bs lanes only). bs in {64,128,256}
                // is a multi-warp tile that needs whole-block construct uniformity
                // -> route through the same templated full-batch runner with n==1
                // (one real team + construct-pad on the rest). Thread 0 reads the
                // single slot once and broadcasts via s_team_ptr[0].
                if (threadIdx.x == 0)
                    s_team_ptr[0] = (unsigned long long)ring->read_claimed(base);
                __syncthreads();
                Task task = (Task)s_team_ptr[0];
                const uint32_t bs = task->block_size;
                if (bs <= WS_WORKER_WIDTH) {
                    if (threadIdx.x < bs)
                        ws_run_team_task(task, bs, threadIdx.x, &smem[0], ws->smem_bytes);
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        __threadfence();
                        task->destroy();
                        global_free((void*)task);
                        atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
                        atomicAdd(&ws->running_tasks,     (unsigned long long)(-1));
                    }
                } else {
                    // Multi-warp single task: push it back as a 1-element run for
                    // its class queue next wave, OR run inline via the full-batch
                    // runner with n==1. We already have the ptr in s_team_ptr[0];
                    // re-publish to the proper class queue and let a class wave run
                    // it (keeps multi-warp construction uniform). outstanding stays
                    // counted (no extra bump — it was counted at original submit);
                    // release the in-flight count (it'll be re-bumped on re-claim).
                    if (threadIdx.x == 0) {
                        if (!ws->sm_q(shard, Executor::size_class(bs))->push(task)) {
                            bool ok = ws->spill.push(task);
                            andes_assert(ok, "WS multiwarp re-publish: ring + spill full\n");
                            (void)ok;
                        }
                        atomicAdd(&ws->running_tasks, (unsigned long long)(-1));
                    }
                    __syncthreads();
                }
            }
        } else if (state == 3) {
            // ---- WIDE for_each chunk: grid-stride [s_wcb, s_wcb+s_wg) across the
            // block's BLK threads (bs==1 -> block_id=0, per-thread disjoint smem).
            // No __syncthreads inside the loop: each thread owns its smem slice and
            // its own logical_tids, so trip-count divergence is safe.
            WideTaskDesc* d = s_wdesc;
            andes_assert(d != nullptr, "WS wide-run: s_wdesc is null in state==3\n");
            Task task = (Task)d->task;
            const unsigned long long cb = s_wcb;
            const uint32_t g = s_wg;
            // Invariants (debug-only): the desc must hold a real task, the chunk
            // must be non-empty and within the wide-chunk bound, and it must not
            // run past the desc's logical extent (a chunk that overruns d->n would
            // execute logical_tids that were never part of this for_each).
            andes_assert(task != nullptr, "WS wide-run: WideTaskDesc.task is null\n");
            andes_assert(g > 0u && g <= WS_WIDE_CHUNK,
                "WS wide-run: chunk length g=", g, " out of (0, WS_WIDE_CHUNK=",
                (uint32_t)WS_WIDE_CHUNK, "]\n");
            andes_assert(cb + (unsigned long long)g <= d->n,
                "WS wide-run: chunk [", cb, ",", cb + (unsigned long long)g,
                ") overruns desc extent n=", d->n, "\n");
            // FAST PATH: a fused fast-path reduce ([T*,F*,REDUCE]) batches the
            // whole chunk into ONE commit per block via a block tree-reduce,
            // instead of a per-element commit() atomic (1M atomics onto one
            // accumulator for a wide for_each→reduce). The call is block-
            // collective and returns the SAME value on every thread (it keys off
            // the task's compile-time type), so the branch is block-uniform — no
            // __syncthreads divergence. Returns false for everything else
            // (deterministic reduce, user-operator reducers, aggregate, multiple
            // reducers, …) → the safe per-tid loop below.
            bool batched = task->run_wide_reduce_batch((void*)ws, smem, ws->smem_bytes, BLK, cb, g);
            if (!batched) {
                const uint32_t tsb = ws->smem_bytes / BLK;
                const uint32_t tsw = tsb / (uint32_t)sizeof(uint32_t);
                for (uint32_t off = threadIdx.x; off < g; off += BLK) {
                    uint32_t* ts = &smem[threadIdx.x * tsw];
                    ts[0] = 16; ts[1] = tsb;             // per-thread smem header
                    smem_allocator alloc(smem_allocator_null);
                    alloc.memory = ts;
                    task->run(alloc, /*epoch_token=*/0, cb + off, /*block_id=*/0);
                }
            }
            __threadfence();                             // chunk bodies + child pushes visible
            __syncthreads();                             // all threads finished their slice
            if (threadIdx.x == 0) {
                unsigned long long prev = atomicAdd(&d->ran, (unsigned long long)g);
                // Release this chunk's in-flight token (after ran++ — the EXTRACT
                // drain gate stays closed until the LAST chunk's token is released).
                atomicAdd((unsigned long long*)&ws->running_tasks, (unsigned long long)(-1));
                if (prev + (unsigned long long)g == d->n) {
                    // RETIRE-ONCE: unique finisher (ran reaches n exactly once).
                    __threadfence();
                    task->destroy();
                    if (!task->is_embedded) global_free((void*)task);
                    atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
                    // desc is NOT freed/recycled within the launch (leak-into-pool):
                    // a late peeker that already read the tagged ptr can still read
                    // d->n / d->next_chunk safely and no-op on exhaustion.
                }
            }
            __syncthreads();
        } else {
            // state == 0: empty this attempt. Exponential backoff (capped) to keep
            // idle blocks from hammering the shared drain-coordination atomics;
            // fall through to the barrier (never `continue` past barrier #2, or the
            // leader would race ahead and overwrite s_* while peers are mid-read).
            __nanosleep(idle_backoff);
            idle_backoff = (idle_backoff < 4096u) ? (idle_backoff << 1) : 4096u;
        }

        // ---- (4) WAVE BARRIER #2: re-converge before the next fetch ----
        __syncthreads();
    }
#ifdef ANDES_WS_PROFILE
    if (threadIdx.x == 0)
        atomicMax(&ws->prof_max_block_cycles, (unsigned long long)clock64() - t_start);
#endif
}

// ---------------------------------------------------------------------------
// Deferred-free drain (end of the WS region). Grid-strides the executor's
// free_queue [head, tail) and global_free()s every pointer. Launched after the
// megakernel returns, so all deferred scratch is dead and freed in bulk — the
// WS analogue of the bulk-sync drain_free_queue, minus rounds/grace.
// ---------------------------------------------------------------------------
template <typename Executor>
__global__ void ws_free_drain_kernel(Executor* ws) {
    using Task = typename Executor::TaskType;
    WSRing<Task>& fq = ws->free_queue;
    // Snapshot the count; the queue is quiescent here (megakernel returned), so
    // tail is final. Each entry was push()'d with its ready flag set.
    unsigned long long h = fq.head;
    unsigned long long t = fq.tail;
    unsigned long long n = (t > h) ? (t - h) : 0ull;
    for (unsigned long long i = (unsigned long long)gpu_error::get_tid(); i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        uint64_t slot = (h + i) & fq.mask();
        global_free((void*)fq.buf[slot]);
    }
}

}  // namespace andes

#endif  // ANDES_WORK_STEALING_EXECUTOR_CUH
