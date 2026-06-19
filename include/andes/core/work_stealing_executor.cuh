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

    // TODO(ws-3b): bulk_claim(want,&n) — one atomicAdd(&head,granted) for a
    //   contiguous run (clamped to tail), and read_claimed(idx) to materialize
    //   each. bulk_steal is the same against a peer ring. Coalesces the head
    //   atomic across a whole block's worth of tasks (the wave-loop win).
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
// Persistent work-stealing megakernel (Phase 2 entry point).
//
// SUB-BLOCK WORKERS, NO __syncthreads(). A physical CUDA block of
// ExecutorBlockSize threads is partitioned into W = ExecutorBlockSize /
// WS_WORKER_WIDTH INDEPENDENT logical workers, each WS_WORKER_WIDTH lanes wide
// (default 32 = one warp). Each worker pops its OWN task from the global ring,
// runs it across its lanes, frees it, and loops — entirely on its own schedule.
// Workers in the same block run DIFFERENT tasks concurrently and reform without
// ever waiting on each other.
//
// This is possible because the megakernel uses NO block-wide barrier:
//   - the popped task pointer + control state are broadcast leader->lanes via
//     __shfl_sync over the worker's own warp mask (no shared memory, no
//     __syncthreads),
//   - the smem allocator is sliced per worker and built with the no-__syncthreads
//     constructor (each worker owns a disjoint smem region; intra-worker
//     visibility is warp-scoped),
//   - the only collective a TASK BODY may use is therefore warp-scoped, which is
//     independent per warp.
//
// CO-TENANCY GATE: because there is no block-wide barrier, a task body must NOT
// synchronize across a domain wider than its WIDTH-lane worker.
//   - INCREMENT 2a (this file): a worker hosts WIDTH/block_size cooperative tiles
//     of `block_size` lanes each. Task bodies sync via
//     cg::tiled_partition<block_size>(this_thread_block()) keyed off threadIdx.x,
//     so each tile is a self-contained WITHIN-WARP sync domain (tile.sync() lowers
//     to a sub-warp __syncwarp). This covers block_size ∈ {1,2,4,8,16,32}
//     (power-of-two divisors of WIDTH) and any n_threads_in_task (grid-strided
//     over logical_tid). The block_size==1 population (for_each children, recurse
//     subtasks, single-thread transforms) is the common case; small-tile reduces
//     /transforms get the multi-block_id path.
//   - INCREMENT 2b (deferred, TODO at the loop tail): block_size > WIDTH
//     (64/128/256) needs MULTIPLE adjacent workers joined into one bs-aligned team
//     with a PTX named barrier; block_size > ExecutorBlockSize is rejected.
// ---------------------------------------------------------------------------
template <typename Executor>
__global__ void ws_megakernel(Executor* ws) {
    using Task = typename Executor::TaskType;

    constexpr uint32_t WIDTH = WS_WORKER_WIDTH;
    static_assert(WIDTH > 0 && (WIDTH & (WIDTH - 1)) == 0,
                  "WS_WORKER_WIDTH must be a power of two");
    static_assert(WIDTH <= 32, "WS_WORKER_WIDTH must be <= warpSize (warp-scoped "
                  "broadcast/sync only works within a warp)");
    static_assert(Executor::ExecutorBlockSize % WIDTH == 0,
                  "WS_WORKER_WIDTH must divide ExecutorBlockSize evenly");

    extern __shared__ uint32_t smem[];

    // Worker geometry inside this physical block.
    const uint32_t workers_per_block = Executor::ExecutorBlockSize / WIDTH;
    const uint32_t lane     = threadIdx.x & (WIDTH - 1);       // lane within worker
    const uint32_t worker_in_block = threadIdx.x / WIDTH;      // which worker
    const bool     is_leader = (lane == 0);
    // Stable, globally-unique worker id (for future per-worker deque routing).
    const uint32_t worker_id = blockIdx.x * workers_per_block + worker_in_block;
    // SM shard this block drains/steals against (PHASE 3a: blockIdx.x % num_sms;
    // %smid behind WS_SHARD_BY_SMID). All workers in a block share the shard.
#ifdef WS_SHARD_BY_SMID
    uint32_t smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
    const uint32_t shard = smid_ % ws->num_sms;
#else
    const uint32_t shard = (uint32_t)(blockIdx.x % ws->num_sms);
#endif
    (void)worker_id;

    // Warp mask covering exactly this worker's lanes. WIDTH==32 -> full warp;
    // narrower workers pack multiple per warp, so build the sub-mask.
    const uint32_t base_lane = (threadIdx.x % warpSize) & ~(WIDTH - 1);
    const uint32_t worker_mask = ((WIDTH == 32) ? 0xFFFFFFFFu
                                                : (((1u << WIDTH) - 1u) << base_lane));

    // Per-worker disjoint smem slice (so concurrent workers' bump allocators
    // never collide). smem_bytes is the WHOLE block's dynamic smem; split it.
    const uint32_t worker_smem_bytes = ws->smem_bytes / workers_per_block;
    const uint32_t worker_smem_words = worker_smem_bytes / (uint32_t)sizeof(uint32_t);
    uint32_t* const worker_smem = &smem[worker_in_block * worker_smem_words];

    for (;;) {
        // ---- Leader (lane 0) finds work / detects termination ----
        // Result encoded in a single int so we can broadcast it with one shuffle:
        //   2 = terminate, 1 = have work, 0 = empty-this-attempt (backoff+retry).
        int      state = 0;
        Task     task  = nullptr;
        if (is_leader) {
            Task t = ws->find_work(shard);
            if (t != nullptr)               { task = t; state = 1; }
            else if (ws->termination_reached()) { state = 2; }
            else                            { state = 0; }
        }
        // Broadcast control + pointer from the leader to this worker's lanes via
        // warp shuffle (no shared memory, no block barrier). A 64-bit pointer
        // needs two 32-bit shuffles.
        state = __shfl_sync(worker_mask, state, base_lane, WIDTH);
        if (state == 2) break;             // this worker is done (independent of peers)
        if (state == 0) {
            __nanosleep(64);               // backoff; no barrier, peers unaffected
            continue;
        }

        // state == 1: broadcast the task pointer to all lanes of this worker.
        {
            unsigned long long pv = (unsigned long long)task;
            uint32_t lo = (uint32_t)(pv & 0xFFFFFFFFull);
            uint32_t hi = (uint32_t)(pv >> 32);
            lo = __shfl_sync(worker_mask, lo, base_lane, WIDTH);
            hi = __shfl_sync(worker_mask, hi, base_lane, WIDTH);
            task = (Task)(((unsigned long long)hi << 32) | (unsigned long long)lo);
        }

        const uint32_t bs = task->block_size;
        const uint64_t n_logical = task->n_threads_in_task;
        const uint64_t total_threads_needed = n_logical * bs;

        // INCREMENT 2a — single-warp teams. A worker (one warp of WIDTH lanes)
        // hosts WIDTH/bs cooperative tiles of `bs` lanes each. The task body
        // synchronizes via cg::tiled_partition<bs>(this_thread_block()) keyed off
        // threadIdx.x, so each `bs`-lane tile is a self-contained sync domain
        // entirely WITHIN this warp (tile.sync() lowers to __syncwarp on the
        // tile's lanes) — no block-wide barrier, no __syncthreads(). We grid-
        // stride over logical_tid so n_logical can exceed the tiles-per-warp.
        //
        // GATE: bs must be a power-of-two divisor of WIDTH (so the warp holds
        // whole tiles and threadIdx.x is bs-aligned -> tile.thread_rank()==block_id).
        // bs > WIDTH (multi-warp teams: 64/128/256) is Increment 2b (worker join
        // + named barriers); asserted out here.
        andes_assert(bs <= WIDTH && (WIDTH % bs) == 0,
                     "ws Increment 2a: task block_size=", bs,
                     " must be a power-of-two divisor of WS_WORKER_WIDTH=", WIDTH,
                     " (multi-warp teams bs>WIDTH are Increment 2b)\n");

        const uint32_t tiles_per_warp = WIDTH / bs;     // cooperative tiles in this warp
        const uint32_t my_tile        = lane / bs;      // which tile this lane is in
        const uint32_t my_block_id    = lane % bs;      // == tile.thread_rank() (bs-aligned)

        // Fresh per-worker smem allocator. ONLY the leader writes the 16-byte
        // header (bump pointer + capacity); __syncwarp publishes it to this
        // worker's lanes (warp-scoped, independent of other workers). The lanes
        // then ADOPT the already-initialized region without re-writing it: we
        // build the handle via the null-sentinel ctor and set .memory directly,
        // so no lane races the leader's header write. (The block-wide and
        // no_sync ctors both have every thread write+read the header, which
        // racecheck flags here since there is no block barrier to order them.)
        if (is_leader) {
            worker_smem[0] = 16;                 // bump pointer (after 16B header)
            worker_smem[1] = worker_smem_bytes;  // capacity
        }
        __syncwarp(worker_mask);                 // publish header to this worker's lanes
        smem_allocator allocator(smem_allocator_null);  // handle only — no header touch
        allocator.memory = worker_smem;          // adopt the leader-initialized region

        // Grid-stride over logical_tid in units of tiles_per_warp. CRUCIAL: the
        // gate is per-TILE-uniform — every lane of a tile shares the same
        // logical_tid (logical_tid = internal_tid / bs is constant within a
        // tile), so a whole tile enters or skips together and the body's
        // tile.sync() always sees all its lanes present. We do NOT gate by
        // `lane < total_threads_needed` (that would split a tile mid-barrier).
        for (uint64_t logical_tid = my_tile; logical_tid < n_logical;
             logical_tid += tiles_per_warp) {
            // epoch_token = 0 (no rounds). The body may submit() children, each
            // of which bumps outstanding BEFORE publishing.
            task->run(allocator, /*epoch_token=*/0, logical_tid, (uint32_t)my_block_id);
        }
        // Re-converge this worker's lanes before the leader retires the task, so
        // every lane's submit() pushes have completed (warp-scoped only).
        __syncwarp(worker_mask);

        if (is_leader) {
            // Fence so children this worker published are globally visible BEFORE
            // we decrement outstanding — this ordering makes outstanding==0 a safe
            // termination authority.
            __threadfence();
            task->destroy();
            global_free((void*)task);
            // atomicSub has no 64-bit overload; subtract via two's-complement add.
            atomicAdd(&ws->outstanding_tasks, (unsigned long long)(-1));
        }
        // No __syncwarp needed here: non-leader lanes loop back independently to
        // the next find_work; correctness rests on the global ring + outstanding.
    }

    // TODO(ws-phase2): per-worker deque drain (route via worker_id), random-victim
    //   stealing, epoch reclamation (try_reclaim).
    // TODO(ws-2b): multi-warp teams for block_size > WS_WORKER_WIDTH (64/128/256):
    //   join ceil(bs/WIDTH) bs-aligned adjacent workers into one team via a shared
    //   per-block conscription table (atomic CAS, no __syncthreads), run the body
    //   bracketed by a PTX named barrier `bar.sync id,bs` with a team-derived id
    //   (independent of other teams' barriers), then break. Recirculate (raw
    //   fallback_push, no outstanding change) when bs-aligned neighbors aren't all
    //   free. Reject bs > ExecutorBlockSize. See the Increment 2 plan.
}

}  // namespace andes

#endif  // ANDES_WORK_STEALING_EXECUTOR_CUH
