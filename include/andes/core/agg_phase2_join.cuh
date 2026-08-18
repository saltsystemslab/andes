// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file agg_phase2_join.cuh
 * @brief Parallel finalize for Phase 2 (stride-1, LocalVector lambda return).
 *
 * Replaces the previous single-thread loop that copied each leaf's per-buf
 * data into out_buf and freed the per-leaf buffer one slot at a time.
 * At scale (25 M leaves × K elements), the serial loop was the dominant
 * cost — 59 s for 100 M elements at the perf baseline.
 *
 * Pipeline (two tasks, mirroring Phase 3's prefix → materialize handoff):
 *
 *   Phase2PrefixTask  (1 CUDA block, BS=256 threads):
 *     - Block-scan over slots[i].count → exclusive prefix[i].
 *     - Allocates out_buf (sized to total count).
 *     - Submits Phase2GatherTask.
 *
 *   Phase2GatherTask  (multi-block, TILE=256 threads, SLOTS_PER_BLOCK slots/block):
 *     - Each block walks its assigned slots. For slot i, all TILE threads
 *       cooperatively copy contrib.data[0..count) into out_buf[prefix[i]..],
 *       then thread 0 frees contrib.data. Free is parallelised across
 *       slots-in-block; per-slot it's still one free, but at the grid level
 *       there are 128 K concurrent frees instead of one serial chain.
 *     - Last block (atomicSub on pending_blocks) sets meta->vector and
 *       defers the EXTRACT_AGGREGATE_RESULT continuation.
 */

#ifndef ANDES_AGG_PHASE2_JOIN_CUH
#define ANDES_AGG_PHASE2_JOIN_CUH

#include <andes/core/task_base.cuh>
#include <andes/core/det_aggregate_view.cuh>
#include <andes/operations/reduce.cuh>          // DeterministicAggregateMetadata
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/det_agg_result.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cstdint>

namespace andes {

namespace detail {

// Scratch needed by block_exclusive_scan_256 — 8 warp-totals + 8 warp-bases
// + 1 block-total. Caller allocates this once via the per-block smem
// allocator and reuses it across every call inside the scan loop. Plain
// global memory works too if the caller passes a global pointer; we just
// require all 256 threads to see the same address.
struct BlockScanScratch {
    uint64_t warp_totals[8];
    uint64_t warp_bases[8];
    uint64_t block_total;
};

// In-block exclusive scan over `value` (per-thread input) for a block of
// exactly BS == 256 threads laid out as 8 warps of 32 lanes. Returns the
// thread's exclusive prefix. `block_total_out` (broadcast to all threads)
// receives the inclusive prefix of the last lane in the block — i.e. the
// sum of all per-thread `value`s in this call.
//
// `scratch` is a per-CUDA-block area allocated by the caller (e.g. via
// ctx's smem allocator). Static __shared__ would be unsafe here on
// Blackwell — see memory note in CLAUDE.md.
__device__ inline uint64_t block_exclusive_scan_256(
    uint64_t value, uint64_t& block_total_out,
    BlockScanScratch* scratch)
{
    namespace cg = cooperative_groups;
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;

    // Warp-local exclusive scan (cg::exclusive_scan supports tile-partition
    // sizes ≤ 32, which is what we use here).
    const uint64_t warp_excl =
        cg::exclusive_scan(warp, value, cg::plus<uint64_t>());
    const uint64_t warp_total = warp_excl + value;  // inclusive in this lane

    if (lane == 31u) scratch->warp_totals[warp_id] = warp_total;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint64_t acc = 0;
        for (uint32_t w = 0; w < 8u; ++w) {
            scratch->warp_bases[w] = acc;
            acc += scratch->warp_totals[w];
        }
        scratch->block_total = acc;
    }
    __syncthreads();

    block_total_out = scratch->block_total;
    return scratch->warp_bases[warp_id] + warp_excl;
}

}  // namespace detail

// Per-scan-block global scratch used by Phase2PrefixTask. One entry per
// scan block; the entry function allocates the whole array up front and
// the gather task frees it in the last block.
struct PrefixScratch {
    detail::BlockScanScratch scan;
    uint64_t                 running_base;
};

// Forward decls.
template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct Phase2GatherTask;

template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct Phase2PrefixTask : GpuTaskBase {
    using SlotT             = LeafContrib<E>;
    using ViewT             = DetAggregateView<SlotT>;
    using MetaT             = DeterministicAggregateMetadata<E>;
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    static constexpr uint32_t BS     = 256;
    // Upper bound on the number of scan blocks. H200 has 132 SMs × ~32
    // resident blocks/SM, so 1024 fits comfortably on-chip in a single
    // wave — important because the gather task uses block_bases[b] for
    // b = i / L_per_block, and that mapping assumes every scan block ran
    // to completion before the gather starts.
    static constexpr uint32_t MAX_NB = 1024u;

    ViewT*              view;
    MetaT*              meta;
    uint64_t            n;               // slot count
    uint64_t            L;               // slots per scan block (ceil(n/NB))
    uint32_t            NB;              // active scan blocks
    uint64_t*           prefix;          // [n+1], LOCAL exclusive prefix written here
    uint64_t*           block_sums;      // [NB], total count per scan block
    uint64_t*           block_bases;     // [NB+1], filled by last block (exclusive scan of block_sums)
    PrefixScratch*      scratch;         // [NB], per-block global scan scratch (no static smem)
    uint32_t            pending_blocks;
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ Phase2PrefixTask(
        ViewT* v, MetaT* m, uint64_t n_slots,
        uint64_t per_block, uint32_t num_blocks,
        uint64_t* pre, uint64_t* bsums, uint64_t* bbases,
        PrefixScratch* sc,
        CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase(/*n_threads*/ num_blocks, /*block_size*/ BS),
          view(v), meta(m), n(n_slots), L(per_block), NB(num_blocks),
          prefix(pre), block_sums(bsums), block_bases(bbases),
          scratch(sc),
          pending_blocks(num_blocks),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &Phase2PrefixTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<Phase2PrefixTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*alloc*/, uint32_t /*round*/,
                        uint64_t logical_tid, uint32_t block_rank) override {
        SlotT*    slots = view->slots();
        const uint32_t b = static_cast<uint32_t>(logical_tid);
        const uint64_t lo = b * L;
        const uint64_t hi = (lo + L < n) ? (lo + L) : n;

        // Per-scan-block scratch lives in global memory (allocated by the
        // entry function, one entry per scan block). No static __shared__ /
        // smem allocator gymnastics — every thread sees the same pointer
        // for free, and the scratch volume (144 B × NB ≤ 1024 blocks ≈
        // 144 KB total) is far below interesting memory.
        auto& sc = scratch[b];
        if (block_rank == 0) sc.running_base = 0u;
        namespace cg = cooperative_groups;
        cg::this_thread_block().sync();

        // Step 1: walk this block's slot range in BS-sized chunks, writing
        // the LOCAL exclusive prefix (relative to lo) into prefix[i].
        for (uint64_t base = lo; base < hi; base += BS) {
            const uint64_t i = base + block_rank;
            const uint64_t cnt = (i < hi) ? slots[i].count : 0u;

            uint64_t chunk_total = 0;
            const uint64_t excl =
                detail::block_exclusive_scan_256(cnt, chunk_total, &sc.scan);

            if (i < hi) prefix[i] = sc.running_base + excl;
            cg::this_thread_block().sync();
            if (block_rank == 0) sc.running_base += chunk_total;
            cg::this_thread_block().sync();
        }

        // Step 2: thread 0 publishes this block's total and announces done.
        // The block that brings pending_blocks to 0 runs the cross-block
        // scan + gather dispatch.
        if (block_rank == 0) {
            block_sums[b] = sc.running_base;
            __threadfence();
            const uint32_t prev = atomicSub(&pending_blocks, 1u);
            if (prev != 1u) return true;
        } else {
            return true;
        }

        // ── Last-block-only path ────────────────────────────────────────
        // (Only thread 0 of the last block executes this; that's fine —
        // the work it does is a scan of NB ≤ 1024 values plus a couple of
        // global_mallocs. Cheap on its own; we just need somebody to do
        // it once all scan blocks have published.)
        __threadfence();
        uint64_t total = 0;
        for (uint32_t bi = 0; bi < NB; ++bi) {
            block_bases[bi] = total;
            total += block_sums[bi];
        }
        block_bases[NB] = total;
        prefix[n] = total;
        __threadfence();

        E* out_buf = nullptr;
        if (total > 0u) {
            void* obm = andes::global_malloc(total * sizeof(E));
            andes_assert(obm != nullptr,
                         "Phase2PrefixTask: out_buf alloc failed (total=", total, ")\n");
            out_buf = static_cast<E*>(obm);
        }

        using GatherT = Phase2GatherTask<E, TaskPathType, ContinuationIndex,
                                          InitialArgsTuple, CurrentArgsPack, ExecutorType>;
        void* gm = andes::global_malloc(sizeof(GatherT));
        andes_assert(gm != nullptr,
                     "Phase2PrefixTask: gather task alloc failed\n");
        auto* g = new (gm) GatherT(
            view, meta, n, L, NB, prefix, block_sums, block_bases, scratch,
            out_buf, total,
            task_path_ptr, executor, init_args, guaranteed_first);
        g->reducer_ptr        = this->reducer_ptr;
        g->future_ptr         = this->future_ptr;
        g->carry_ptr          = this->carry_ptr;
        g->parent_reducer_ptr = this->parent_reducer_ptr;
        __threadfence();
        executor->defer(g);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct Phase2GatherTask : GpuTaskBase {
    using SlotT             = LeafContrib<E>;
    using ViewT             = DetAggregateView<SlotT>;
    using MetaT             = DeterministicAggregateMetadata<E>;
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    // Warp-sized task team: each task is one warp, multiple tasks fit per
    // CUDA block. Saves 8× the CUDA-block count vs a 256-thread team and
    // lets us sync via tile.sync() inside the inner loop instead of
    // __syncthreads (which would deadlock across other warp-tasks sharing
    // the CUDA block).
    static constexpr uint32_t TILE            = 32u;
    static constexpr uint32_t SLOTS_PER_BLOCK = 32u;

    ViewT*              view;
    MetaT*              meta;
    uint64_t            n;
    uint64_t            L;             // slots per scan block (from prefix task)
    uint32_t            NB;            // number of scan blocks
    uint64_t*           prefix;        // [n+1], LOCAL exclusive prefix within each scan block
    uint64_t*           block_sums;    // [NB] — kept so we can free it here
    uint64_t*           block_bases;   // [NB+1], absolute base of each scan block
    PrefixScratch*      scratch;       // [NB], per-scan-block scratch from prefix task — freed here
    E*                  out_buf;       // total entries (or nullptr if total==0)
    uint64_t            total;
    uint32_t            pending_blocks;
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ Phase2GatherTask(
        ViewT* v, MetaT* m, uint64_t n_slots,
        uint64_t per_block, uint32_t num_scan_blocks,
        uint64_t* pre, uint64_t* bsums, uint64_t* bbases, PrefixScratch* sc,
        E* ob, uint64_t tot,
        CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase(
            static_cast<uint32_t>((n_slots + SLOTS_PER_BLOCK - 1u) / SLOTS_PER_BLOCK),
            TILE),
          view(v), meta(m), n(n_slots), L(per_block), NB(num_scan_blocks),
          prefix(pre), block_sums(bsums), block_bases(bbases), scratch(sc),
          out_buf(ob), total(tot),
          pending_blocks(
            static_cast<uint32_t>((n_slots + SLOTS_PER_BLOCK - 1u) / SLOTS_PER_BLOCK)),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &Phase2GatherTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<Phase2GatherTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*alloc*/, uint32_t /*round*/,
                        uint64_t logical_tid, uint32_t lane) override {
        namespace cg = cooperative_groups;
        // Each task team is one warp. tile.sync()/tile.shfl() coordinate
        // just the 32 lanes belonging to this task, so other warps in the
        // same CUDA block (running their own gather tasks) don't matter.
        auto warp = cg::tiled_partition<32>(cg::this_thread_block());

        SlotT* slots = view->slots();
        const uint64_t base_slot =
            logical_tid * static_cast<uint64_t>(SLOTS_PER_BLOCK);

        for (uint32_t s = 0; s < SLOTS_PER_BLOCK; ++s) {
            const uint64_t i = base_slot + s;
            const bool in_range = (i < n);

            // Lane 0 reads the slot + computes the absolute prefix; the
            // result is broadcast via warp.shfl — no smem, no
            // __syncthreads.
            uint64_t           count = 0;
            unsigned long long src_addr = 0;
            uint64_t           off   = 0;
            if (lane == 0 && in_range) {
                const SlotT contrib = slots[i];
                const uint32_t scan_b = static_cast<uint32_t>(i / L);
                count    = contrib.count;
                src_addr = reinterpret_cast<unsigned long long>(contrib.data);
                off      = block_bases[scan_b] + prefix[i];
            }
            count    = warp.shfl(count,    0);
            src_addr = warp.shfl(src_addr, 0);
            off      = warp.shfl(off,      0);
            E* const src = reinterpret_cast<E*>(src_addr);

            // Parallel copy across the 32 lanes.
            for (uint64_t j = lane; j < count; j += TILE) {
                out_buf[off + j] = src[j];
            }
            warp.sync();

            if (lane == 0 && src != nullptr) {
                andes::global_free(src);
            }
            warp.sync();
        }

        // Last warp-task: publish result + defer continuation. (Each
        // task's lane 0 atomicSubs pending_blocks once; the one that
        // brings it to 0 owns finalization.)
        if (lane == 0) {
            __threadfence();
            const uint32_t prev = atomicSub(&pending_blocks, 1u);
            if (prev == 1u) {
                __threadfence();

                void* rm = andes::global_malloc(sizeof(DetAggResult<E>));
                andes_assert(rm != nullptr,
                             "Phase2GatherTask: DetAggResult alloc failed\n");
                auto* vec = new (rm) DetAggResult<E>{out_buf, total};
                meta->vector = vec;
                __threadfence();

                andes::global_free(prefix);
                andes::global_free(block_sums);
                andes::global_free(block_bases);
                andes::global_free(scratch);
                andes::global_free(view);

                auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                    make_arg_pack(vec),
                    this->reducer_ptr,
                    this->future_ptr,
                    this->carry_ptr,
                    this->parent_reducer_ptr,
                    guaranteed_first);
                andes_assert(next_task != nullptr,
                             "Phase2GatherTask: continuation alloc failed\n");
                next_task->det_view_array     = nullptr;
                next_task->det_view_slot_idx  = 0;
                next_task->det_subtask_count  = 0;
                next_task->det_subtask_chain  = nullptr;
                next_task->det_aggregate_view = nullptr;
                executor->defer(next_task);

                // We ran in round R. next_task (the user's continuation)
                // runs in R+1 and reads vec->data (= out_buf) and vec->size.
                // Both are safe to release at end of R+1; defer_free with
                // counter=1 (drain decrements to 0 in R, swaps active, drains
                // and frees at end of R+1). Mirrors Phase 1's lifetime.
                if (out_buf != nullptr) executor->defer_free(static_cast<void*>(out_buf), 1u);
                executor->defer_free(static_cast<void*>(vec), 1u);
            }
        }
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// Entry point — called from task.cuh's Phase 2 finalize site instead of
// running the gather inline.
template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
__device__ void aggregate_phase2_finalize(
    DetAggregateView<LeafContrib<E>>* view,
    DeterministicAggregateMetadata<E>* meta,
    typename std::remove_reference_t<TaskPathType>* task_path_ptr,
    ExecutorType* executor,
    CurrentArgsPack current_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    bool guaranteed_first,
    uint32_t round)
{
    using PrefixT = Phase2PrefixTask<E, TaskPathType, ContinuationIndex,
                                      InitialArgsTuple, CurrentArgsPack, ExecutorType>;

    const uint64_t n = view->slot_count();

    // Pick NB so every scan block is resident on H200 in one wave
    // (≤ 132×32 = 4224 concurrent blocks), and each block has at least
    // BS = 256 slots of work. Tiny n → fall back to single block, which
    // keeps small-n cases (e.g. correctness tests at N=16) cheap.
    constexpr uint32_t BS     = PrefixT::BS;
    constexpr uint32_t MAX_NB = PrefixT::MAX_NB;
    uint32_t NB;
    if (n <= BS) {
        NB = 1u;
    } else {
        const uint64_t blocks_needed = (n + BS - 1u) / BS;
        NB = (blocks_needed > MAX_NB) ? MAX_NB
                                       : static_cast<uint32_t>(blocks_needed);
    }
    const uint64_t L = (n + NB - 1u) / NB;

    void* pm = andes::global_malloc((n + 1u) * sizeof(uint64_t));
    andes_assert(pm != nullptr,
                 "aggregate_phase2_finalize: prefix alloc failed (n=", n, ")\n");
    uint64_t* prefix = static_cast<uint64_t*>(pm);

    void* sm = andes::global_malloc(NB * sizeof(uint64_t));
    andes_assert(sm != nullptr,
                 "aggregate_phase2_finalize: block_sums alloc failed (NB=", NB, ")\n");
    uint64_t* block_sums = static_cast<uint64_t*>(sm);

    void* bm = andes::global_malloc((NB + 1u) * sizeof(uint64_t));
    andes_assert(bm != nullptr,
                 "aggregate_phase2_finalize: block_bases alloc failed (NB=", NB, ")\n");
    uint64_t* block_bases = static_cast<uint64_t*>(bm);

    void* xm = andes::global_malloc(NB * sizeof(PrefixScratch));
    andes_assert(xm != nullptr,
                 "aggregate_phase2_finalize: scratch alloc failed (NB=", NB, ")\n");
    PrefixScratch* scratch = static_cast<PrefixScratch*>(xm);

    void* tm = andes::global_malloc(sizeof(PrefixT));
    andes_assert(tm != nullptr,
                 "aggregate_phase2_finalize: prefix task alloc failed\n");
    auto* pt = new (tm) PrefixT(
        view, meta, n, L, NB,
        prefix, block_sums, block_bases, scratch,
        task_path_ptr, executor, current_args, guaranteed_first);
    pt->reducer_ptr        = reducer_ptr;
    pt->future_ptr         = future_ptr;
    pt->carry_ptr          = carry_ptr;
    pt->parent_reducer_ptr = parent_reducer_ptr;
    __threadfence();
    executor->submit(pt, round);
}

}  // namespace andes

#endif  // ANDES_AGG_PHASE2_JOIN_CUH
