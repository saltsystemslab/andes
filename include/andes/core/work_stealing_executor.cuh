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

    // Producer: push a task. Returns false if the ring is full (claimed slot
    // would lap an unconsumed head) — caller spills to intake. Publishes via a
    // release fence + per-slot ready flag (acquire side spins on it in pop).
    __device__ bool push(Task t) {
        unsigned long long idx = atomicAdd(&tail, 1ull);
        // Full check: our slot must not still hold unconsumed work, i.e. the
        // claimed index must not be >= capacity ahead of the consumer cursor.
        // Read head AFTER claiming tail; head can race AHEAD of idx (a consumer
        // popped our predecessors), so only treat it as overflow when idx is
        // genuinely >= head + capacity — guard the unsigned subtraction against
        // underflow (idx < h => not full, consumer is ahead of us).
        unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
        if (idx >= h && (idx - h) >= capacity) {
            // 3a sizes rings to the whole workload so this should never fire;
            // intake spill is Phase 3d. Treat as fatal (caller ignores return).
            andes_assert(false,
                "WSRing overflow: slot ", idx, " >= head ", h, " + capacity ",
                capacity, ". Size per-SM rings larger or enable intake spill "
                "(Phase 3d).\n");
            return false;
        }
        uint64_t slot = idx & mask();
        buf[slot] = t;
        __threadfence();                  // publish pointer before ready flag
        atomicExch(&ready[slot], 1);
        return true;
    }

    // Consumer: pop one task, or nullptr if observably empty. CAS-claims a head
    // index only when head < tail, then acquire-spins on the slot's ready flag.
    __device__ Task pop() {
        for (;;) {
            unsigned long long h = atomicAdd((unsigned long long*)&head, 0ull);
            unsigned long long t = atomicAdd((unsigned long long*)&tail, 0ull);
            if (h >= t) return nullptr;                  // observably empty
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
            if (h >= t) { *n_granted = 0; return 0; }            // observably empty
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

    // --- PHASE 3a: per-SM sharded, size-bucketed work store ---------------
    // sm_queues is a [num_sms * WS_N_SIZE_CLASSES] array of WSRings. A block
    // resident on SM shard `s` drains sm_queues[s*classes + cls] cheaply (local)
    // and STEALS from a peer shard's ring only when its own shard is dry. `intake`
    // is the single global overflow/seed ring (billion-scale path; checked before
    // peer-stealing). PHASE 3a routes every task to class 0 (bs==1); size-class
    // routing turns on in Phase 3c.
    static constexpr uint32_t WS_N_SIZE_CLASSES = 4;

    WSRing<Task>*       sm_queues = nullptr;   ///< [num_sms * WS_N_SIZE_CLASSES]
    WSRing<Task>        intake;                 ///< global overflow / host seed

    // --- termination detection (see design doc § Termination) ---
    // increment-BEFORE-publish; decrement AFTER a task's children are published.
    // outstanding_tasks is the SOLE authority and is topology-independent — the
    // many queues do not change termination correctness, only the idle sweep.
    unsigned long long  outstanding_tasks = 0;
    int                 idle_workers       = 0;

    // --- epoch-based reclamation (deferred; nullptr for now) ---
    unsigned long long  global_epoch      = 0;
    unsigned long long* local_epoch        = nullptr;

    // Map a task's block_size (cooperative-team width) to a size class. PHASE 3a
    // routes everything to class 0; this mapping is used from Phase 3c on.
    //   0: bs==1   1: bs in {2..32}   2: bs in {64,128}   3: bs==256
    __host__ __device__ static uint32_t size_class(uint32_t bs) {
        return (bs <= 1) ? 0u : (bs <= 32) ? 1u : (bs <= 128) ? 2u : 3u;
    }

    __device__ WSRing<Task>* sm_q(uint32_t shard, uint32_t cls) {
        return &sm_queues[shard * WS_N_SIZE_CLASSES + cls];
    }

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
        atomicAdd(&outstanding_tasks, 1ull);  // increment BEFORE publish
        // PHASE 3a: class 0 only. (Phase 3c: cls = size_class(t->block_size).)
        uint32_t shard = current_shard();
        // push() asserts-on-full in 3a; intake spill is wired in Phase 3d.
        sm_q(shard, 0)->push(t);
    }

    /// Task not ready (unresolved future input). Re-attempted later; counts as
    /// outstanding until resolved or cancelled (deadlock-breaker: cancel the
    /// whole pending set if a full pass makes zero progress — design doc).
    ///
    /// INCREMENT 1: the synthetic spawn-tree test has no future-blocked tasks,
    /// so this is the minimal "re-enqueue, stay outstanding" path. The megakernel
    /// loop decrements outstanding for EVERY task it runs (including this one)
    /// once run() returns, so to keep a deferred task counted we re-bump
    /// outstanding here BEFORE re-publishing — net effect: the deferred task
    /// stays outstanding exactly once across the defer→rerun cycle, matching the
    /// increment-before-publish invariant. The proper pending/re-try structure +
    /// zero-progress deadlock-breaker is a later increment (design doc §
    /// Termination, deferred tasks).
    __device__ void defer(Task t) {
        andes_assert(t != nullptr, "ws defer: null task\n");
        atomicAdd(&outstanding_tasks, 1ull);  // re-arm; megakernel will sub 1 for this run
        sm_q(current_shard(), 0)->push(t);    // PHASE 3a: class 0 only
    }

    /// Retire `p` for reclamation after `grace` epochs. Replaces the bulk-sync
    /// round-keyed free queue. `grace` maps the old `rounds_remaining` directly
    /// to an epoch delta ("free no earlier than `grace` epochs from now").
    /// TODO(ws-phase2): retire_lists[worker_id].retire(p, global_epoch + grace).
    ///   The 16-byte-alignment trick is dropped (epoch stored explicitly); keep
    ///   the alignment assert only as a cheap sanity check.
    ///
    /// INCREMENT 1: epoch-based reclamation is NOT implemented yet, so this
    /// LEAKS by design (no-op). The synthetic spawn-tree test frees its task
    /// nodes itself (the megakernel destroy()s + global_free()s each task after
    /// it runs); defer_free is only exercised by the Flow operators, which are
    /// not wired to this backend in Increment 1. Reclamation is a later
    /// increment.
    __device__ void defer_free(void* /*p*/, uint32_t /*grace*/ = 0) {
        // TODO(ws-phase2): retire into per-worker EBR list. Increment 1 leaks.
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
            return my_type::generate_on_device(
                resident_blocks_, ring_capacity_, intake_capacity_, smem_bytes_);
        }
    };

    __host__ static Builder builder() { return Builder{}; }

    __host__ static uint64_t next_pow2_u64(uint64_t v) {
        if (v < 2) return 1;
        uint64_t p = 1; while (p < v) p <<= 1; return p;
    }

    // PHASE 3a host setup. generate_on_device's 2nd/3rd args are reinterpreted
    // from Increment 1's (deque_capacity, fallback_capacity) to
    // (per-SM ring capacity, intake capacity). The back-compat alias means a
    // call site passing (0, X, X) gets per-SM rings AND intake each sized to X.
    //
    // Allocates the [num_sms * WS_N_SIZE_CLASSES] sm_queues array + each ring's
    // buf/ready, plus the intake ring. Mirrors MultiQueue::generate_on_device's
    // host-array-then-move_to_device pattern. Capacities are rounded up to a
    // power of two (WSRing uses a mask).
    __host__ static my_type* generate_on_device(uint32_t resident_blocks,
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

        const uint64_t rcap = next_pow2_u64(ring_capacity);
        const uint64_t icap = next_pow2_u64(intake_capacity);
        const uint32_t n_rings = host_version->num_sms * WS_N_SIZE_CLASSES;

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

        auto* device_version = gpu_error::move_to_device(host_version);
        return device_version;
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
        cudaFreeHost(host_version);
    }

    /// Host entry: launch the persistent megakernel and block until all work
    /// drains. Same signature as Executor::launch_tasks() (seam requirement).
    /// INCREMENT 1: a single persistent launch; no per-round relaunch, no Flow
    /// handle finalization (Flow integration is a later increment).
    __host__ void launch_tasks() {
        // NOTE: `this` is a DEVICE pointer here (generate_on_device returns the
        // device copy), matching Executor::launch_tasks()'s convention.
        ws_megakernel<my_type><<<resident_blocks_host(), ExecutorBlockSize, smem_bytes_host()>>>(this);

        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("WorkStealingExecutor launch error: %s\n", cudaGetErrorString(err));
        }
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
        // 2. intake
        t = intake.pop();
        if (t != nullptr) return t;
        // 3. steal from peers — rotated start to spread contention.
        for (uint32_t i = 1; i < num_sms; ++i) {
            uint32_t victim = (shard + i) % num_sms;
            t = sm_q(victim, 0)->pop();
            if (t != nullptr) return t;
        }
        return nullptr;
    }

    /// PHASE 3b bulk fetch: claim a CONTIGUOUS RUN of up to `want` tasks in one
    /// atomic, sized to fill the block. Same fetch priority as find_work (local
    /// SM ring -> intake -> peer steal) but coalesced. On success returns the
    /// WSRing the run was claimed from (so the caller materializes each slot via
    /// ring->read_claimed(base+k)), writes the run base to *base and count to *n.
    /// Returns nullptr with *n==0 when no source had work this attempt. Peer
    /// steals use a smaller want (steal-half) so a thief doesn't drain a victim.
    __device__ WSRing<Task>* find_work_bulk(uint32_t shard, uint32_t want,
                                            unsigned long long* base, uint32_t* n) {
        WSRing<Task>* r;
        // 1. local SM ring (full want — drain own shard aggressively)
        r = sm_q(shard, 0);
        *base = r->bulk_claim(want, n);
        if (*n > 0) return r;
        // 2. global intake (full want)
        r = &intake;
        *base = r->bulk_claim(want, n);
        if (*n > 0) return r;
        // 3. steal from peers — steal-half want, rotated start.
        uint32_t steal_want = (want > 1u) ? (want >> 1) : 1u;
        for (uint32_t i = 1; i < num_sms; ++i) {
            uint32_t victim = (shard + i) % num_sms;
            r = sm_q(victim, 0);
            *base = r->bulk_steal(steal_want, n);
            if (*n > 0) return r;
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
// Persistent work-stealing megakernel — PHASE 3b WAVE LOOP (class 0 / bs==1).
//
// Topology recap (Phases 1-3a): one persistent grid of `resident_blocks` blocks;
// work lives in per-SM sharded WSRings + a global intake; outstanding_tasks is
// the termination authority. PHASE 3b changes the *drain* from per-warp
// one-task-at-a-time to a BLOCK-COALESCED WAVE:
//
//   each wave:
//     (1) leader bulk-claims a contiguous run of up to ExecutorBlockSize tasks
//         from the queues in ONE atomic (find_work_bulk) — collapses up to 256
//         head-CAS contentions into 1, the throughput win for the bs==1 flood.
//     (2) __syncthreads() #1 publishes (ring, base, count, terminate) to the block.
//     (3) every thread runs its grid-strided slice of the claimed run, one task
//         per slot, retiring each (destroy/free/outstanding--).
//     (4) __syncthreads() #2 re-converges before the next wave.
//
// WHY THE BLOCK BARRIER IS LEGAL HERE: it sits at WAVE BOUNDARIES, never inside
// a task body. Within a wave every task is class 0 (bs==1, single-thread,
// width-homogeneous), so no task body executes any block-wide sync — the no-
// __syncthreads-inside-runs property (Increments 1/2a) is preserved. The wave
// barrier only re-coordinates the block's next bulk claim. Heterogeneous-width
// teams (2a tiles / 2b multi-warp) fold into the CONFIGURE phase per size class
// in Phase 3c, where each wave still runs ONE class (homogeneous width).
//
// TODO(ws-3c): size-class routing — a wave fetches from one size class and the
//   configure phase picks geometry: cls 0 -> this bs1 path; cls 1 -> sub-warp
//   cg tiles (ws_run_bs1_task's sibling, the Increment-2a tile loop); cls 2/3 ->
//   joined multi-warp teams + bar.sync (probe-validated). Reject bs>ExecutorBlockSize.
// TODO(ws-3d): global intake spill on local-ring overflow (billion-scale).
// ---------------------------------------------------------------------------
template <typename Executor>
__global__ void ws_megakernel(Executor* ws) {
    using Task = typename Executor::TaskType;

    extern __shared__ uint32_t smem[];

    // SM shard this block drains/steals against (blockIdx.x % num_sms; %smid
    // behind WS_SHARD_BY_SMID).
#ifdef WS_SHARD_BY_SMID
    uint32_t smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
    const uint32_t shard = smid_ % ws->num_sms;
#else
    const uint32_t shard = (uint32_t)(blockIdx.x % ws->num_sms);
#endif

    // Per-thread disjoint smem slice (bs==1 -> one task per thread, so the slice
    // is per physical thread, not per warp-worker). Split the block's dynamic
    // smem ExecutorBlockSize ways.
    const uint32_t thread_smem_bytes = ws->smem_bytes / Executor::ExecutorBlockSize;
    const uint32_t thread_smem_words = thread_smem_bytes / (uint32_t)sizeof(uint32_t);
    uint32_t* const thread_smem = &smem[threadIdx.x * thread_smem_words];

    // Wave-shared control: leader publishes the claim to the whole block.
    __shared__ unsigned long long s_base;
    __shared__ uint32_t           s_count;
    __shared__ int                s_state;   // 0=empty, 1=have work, 2=terminate
    __shared__ WSRing<Task>*      s_ring;

    for (;;) {
        // ---- (1) FETCH PHASE (leader only): one bulk claim, sized to the block ----
        if (threadIdx.x == 0) {
            unsigned long long base = 0; uint32_t n = 0;
            WSRing<Task>* r = ws->find_work_bulk(shard, Executor::ExecutorBlockSize, &base, &n);
            if (n > 0)                           { s_ring = r; s_base = base; s_count = n; s_state = 1; }
            else if (ws->termination_reached())  { s_state = 2; }
            else                                 { s_state = 0; }
        }
        // ---- (2) WAVE BARRIER #1: publish the claim/geometry to the block ----
        // Orders the leader's control writes (s_*) BEFORE every thread's reads.
        __syncthreads();

        int state = s_state;
        if (state == 2) break;                 // all work drained — whole block exits (uniform)

        // ---- (3) RUN PHASE (only when state==1): each thread runs its grid-
        // strided slice. Class 0: bs==1, one task per claimed slot, one physical
        // thread per task. On state==0 (empty this attempt) we skip the run but
        // STILL fall through to WAVE BARRIER #2 — never `continue` past it, or
        // the leader would race ahead and overwrite s_* while peers are mid-read.
        if (state == 1) {
            WSRing<Task>* ring = s_ring;
            const unsigned long long base = s_base;
            const uint32_t n = s_count;
            for (uint32_t k = threadIdx.x; k < n; k += Executor::ExecutorBlockSize) {
                Task task = ring->read_claimed(base + k);
                const uint32_t bs = task->block_size;
                // PHASE 3b is class 0 only; bs>1 routing is Phase 3c.
                andes_assert(bs == 1,
                             "ws Phase 3b: task block_size=", bs,
                             " (>1) but size-class routing (Phase 3c) is not on yet — "
                             "all tasks must be class 0 (bs==1) in 3b\n");
                ws_run_bs1_task(task, thread_smem, thread_smem_bytes);
                // Retire: fence so children this task published are globally visible
                // BEFORE the outstanding decrement (makes outstanding==0 safe).
                __threadfence();
                task->destroy();
                global_free((void*)task);
                atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
            }
        } else {
            // state == 0: empty this attempt. Back off, then fall through to the
            // barrier (do NOT continue — barrier #2 must be reached by all paths
            // so the leader's next-wave s_* writes are ordered after these reads).
            __nanosleep(64);
        }

        // ---- (4) WAVE BARRIER #2: re-converge so the leader's NEXT-wave writes
        // to s_* are ordered strictly after every thread's reads this wave.
        // Reached by both state==1 and state==0 paths (only state==2 breaks).
        __syncthreads();
    }
}

}  // namespace andes

#endif  // ANDES_WORK_STEALING_EXECUTOR_CUH
