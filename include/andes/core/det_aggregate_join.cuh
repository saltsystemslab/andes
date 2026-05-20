/**
 * @file det_aggregate_join.cuh
 * @brief Two-pass cascade + materialize for `deterministic_aggregate` Phase 3.
 *
 * Phase 1 — Cascade (signal-only)
 *   Each leaf writes its value into its body slot, atomicSubs view->pending,
 *   and the cascade propagates UP via tagged slot writes. Each view also
 *   registers itself with `AggregateOpContext->level_views[depth]` at
 *   allocation time (done in task.cuh / task_path.cuh spawn sites).
 *
 *   When root.pending drains to 0, the root drainer sets root.base_offset = 0,
 *   allocates `out_buf` for the total elements, and defers
 *   `AggregateMaterializeLevelTask<level=0>` for Phase 2.
 *
 * Phase 2 — Materialize (per-level, top-down, parallel across views)
 *   D sequential task launches via `executor->defer`, one per cascade depth:
 *   each task processes ALL views at one depth in parallel (one logical
 *   instance per view, TILE threads per block). Per view:
 *     - exclusive prefix scan over slot.count[K] → per-slot offsets
 *     - parallel per-slot dispatch:
 *         LEAF/INLINE → write out_buf[base + slot_off]
 *         VIEW        → set sub_view->base_offset = base + slot_off
 *         CHAIN       → walk chunks, set each sub-view base_offset, free chunks
 *     - free view at exit
 *   Last block at level L defers level L+1, or the epilogue task if L == max_depth.
 *
 * Phase 3 — Epilogue
 *   bulk_init result CV from out_buf, set meta->vector, free out_buf + op_ctx
 *   + level_views, queue EXTRACT_AGGREGATE_RESULT continuation.
 *
 * Why this is faster than the single-finalize-task design:
 *   - Each task launch is parallel across all views at one depth — no
 *     per-block sequential subtree walk.
 *   - Per-view scan + per-slot dispatch is parallel within a block (TILE
 *     threads cooperate).
 *   - All leaves are written by their writer block at the correct offset
 *     directly, no serial concat or DFS walk.
 *   Span: O(D · log K) total per leaf-write path; parallelism N_views at
 *   each level + TILE within each.
 */

#ifndef ANDES_DET_AGGREGATE_JOIN_CUH
#define ANDES_DET_AGGREGATE_JOIN_CUH

#include <andes/core/det_aggregate_view.cuh>
#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
#include <andes/operations/reduce.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <cstdint>

namespace andes {

// Forward declarations.
template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct AggregateMaterializeLevelTask;

template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct AggregateEpilogueTask;

// ── Cascade (Phase 1) ────────────────────────────────────────────────────
//
// `aggregate_cascade_finalize` propagates the cascade UP via tagged slot
// writes (signal-only) until it reaches root. At root, it computes total
// element count, allocates out_buf + sets root.base_offset = 0, and defers
// the level-0 materialize task.

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
__device__ inline void aggregate_cascade_finalize(
    DetAggregateView<LeafContrib<E>>*        view,
    DeterministicAggregateMetadata<E>*       meta,
    std::remove_reference_t<TaskPathType>*   task_path_ptr,
    ExecutorType*                            executor,
    CurrentArgsPack                          init_args,
    ReducerMetadataBase*                     reducer_ptr,
    void*                                    future_ptr,
    void*                                    carry_ptr,
    ReducerMetadataBase*                     parent_reducer_ptr,
    bool                                     /*is_first*/,
    bool                                     guaranteed_first,
    uint32_t                                 round);

// ── Phase 2 task: per-level materialize ──────────────────────────────────
//
// Processes all views at `level` in parallel (one block per view).

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct AggregateMaterializeLevelTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;
    static constexpr uint32_t TILE = 256;

    AggregateOpContext<E>*              op_ctx;
    uint32_t                            level;
    uint32_t                            pending_blocks;   ///< atomic; last block dispatches next stage
    CleanTaskPathType*                  task_path_ptr;
    ExecutorType*                       executor;
    CurrentArgsPack                     init_args;
    bool                                guaranteed_first;

    __device__ AggregateMaterializeLevelTask(
        AggregateOpContext<E>* c,
        uint32_t lvl,
        uint32_t n_views_at_level,
        CleanTaskPathType* tp,
        ExecutorType* exec,
        CurrentArgsPack args,
        bool gf)
        : GpuTaskBase(n_views_at_level, TILE),
          op_ctx(c),
          level(lvl),
          pending_blocks(n_views_at_level),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggregateMaterializeLevelTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggregateMaterializeLevelTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*allocator*/, uint32_t /*round*/,
                        uint64_t logical_tid, uint32_t block_id) override {
        const uint32_t t = block_id;
        const uint32_t my_idx = static_cast<uint32_t>(logical_tid);

        DetAggregateView<LeafContrib<E>>* view = op_ctx->level_views[level][my_idx];
        LeafContrib<E>* slots = view->slots();
        const uint64_t K = view->slot_count();
        const uint64_t base = view->base_offset;
        E* out_buf = op_ctx->out_buf;

        // Cooperative single-thread exclusive scan over slot counts. K is
        // bounded by 2 * fanout per view (typically ≤ 2048); a simple
        // sequential scan by thread 0 is cheap enough for now. A parallel
        // Blelloch scan is the obvious upgrade if profiling shows this hot.
        //
        // We pre-compute the prefix offsets into a scratch buffer in global
        // memory (allocated from gallatin) since shared memory is sized at
        // launch and we don't know K statically.
        uint64_t* slot_offsets = nullptr;
        if (t == 0) {
            void* mem = andes::global_malloc(K * sizeof(uint64_t));
            andes_assert(mem != nullptr,
                         "AggregateMaterializeLevelTask: slot_offsets alloc failed (K=", K, ")\n");
            slot_offsets = static_cast<uint64_t*>(mem);
            uint64_t off = 0;
            for (uint64_t i = 0; i < K; ++i) {
                slot_offsets[i] = off;
                off += slots[i].count;
            }
        }
        // Broadcast slot_offsets pointer to all threads via shared memory.
        __shared__ uint64_t* shared_offsets;
        if (t == 0) shared_offsets = slot_offsets;
        __syncthreads();
        slot_offsets = shared_offsets;

        // Parallel per-slot dispatch.
        for (uint64_t i = t; i < K; i += TILE) {
            const LeafContrib<E>& s = slots[i];
            const uint64_t c = s.count;
            if (c == 0) continue;
            const uint64_t slot_off = base + slot_offsets[i];
            const uintptr_t tag = agg_slot_tag<E>(s);
            if (tag == AGG_TAG_INLINE) {
                out_buf[slot_off] = agg_unpack_inline<E>(s);
            } else if (tag == AGG_TAG_LEAF) {
                E* src = agg_untag_leaf<E>(s);
                for (uint64_t j = 0; j < c; ++j) out_buf[slot_off + j] = src[j];
                if (src != nullptr) andes::global_free(src);
            } else if (tag == AGG_TAG_VIEW) {
                auto* sub = agg_untag_view<E>(s);
                sub->base_offset = slot_off;
                __threadfence();
            } else if (tag == AGG_TAG_CHAIN) {
                // Chain: walk chunks, propagate base_offset to each chunk
                // entry's sub-view (cumulative within the chain), free chunks
                // and chain header.
                auto* chain = agg_untag_chain<E>(s);
                AggregateSubtreeChunk<E>* cur = chain->head;
                uint32_t ci = 0;
                const uint32_t cn = chain->count;
                uint64_t cum = 0;
                while (cur != nullptr && ci < cn) {
                    uint32_t in_chunk = cn - ci;
                    if (in_chunk > AggregateSubtreeChunk<E>::CAPACITY) {
                        in_chunk = AggregateSubtreeChunk<E>::CAPACITY;
                    }
                    for (uint32_t k = 0; k < in_chunk; ++k) {
                        const LeafContrib<E>& ce = cur->slots[k];
                        if (ce.count == 0) continue;
                        const uintptr_t ctag = agg_slot_tag<E>(ce);
                        if (ctag == AGG_TAG_VIEW) {
                            auto* csub = agg_untag_view<E>(ce);
                            csub->base_offset = slot_off + cum;
                            __threadfence();
                        }
                        // (Chain chunk entries are always tagged-view per
                        // the cascade contract; other tags are defensive
                        // and silently skipped here.)
                        cum += ce.count;
                    }
                    ci += in_chunk;
                    auto* next = cur->next;
                    andes::global_free(cur);
                    cur = next;
                }
                andes::global_free(chain);
            }
        }
        __syncthreads();

        // Thread 0: free slot_offsets + view, signal completion. Last block
        // at this level dispatches the next stage (next level or epilogue).
        if (t == 0) {
            if (slot_offsets != nullptr) andes::global_free(slot_offsets);
            andes::global_free(view);
            __threadfence();
            uint32_t prev = atomicSub(&pending_blocks, 1u);
            if (prev == 1u) {
                // Last block at this level — dispatch next stage.
                __threadfence();
                AggregateOpContext<E>* ctx = op_ctx;
                const uint32_t next_level = level + 1u;
                if (next_level <= ctx->max_depth &&
                    next_level < AggregateOpContext<E>::MAX_DEPTH &&
                    ctx->level_count[next_level] > 0u) {
                    // Spawn next level task.
                    using NextTaskT = AggregateMaterializeLevelTask<
                        E, TaskPathType, ContinuationIndex,
                        InitialArgsTuple, CurrentArgsPack, ExecutorType>;
                    void* mem = andes::global_malloc(sizeof(NextTaskT));
                    andes_assert(mem != nullptr,
                                 "AggregateMaterializeLevelTask: next-level task alloc failed\n");
                    auto* nt = new (mem) NextTaskT(
                        ctx, next_level, ctx->level_count[next_level],
                        task_path_ptr, executor, init_args, guaranteed_first);
                    nt->reducer_ptr        = this->reducer_ptr;
                    nt->future_ptr         = this->future_ptr;
                    nt->carry_ptr          = this->carry_ptr;
                    nt->parent_reducer_ptr = this->parent_reducer_ptr;
                    __threadfence();
                    executor->defer(nt);
                } else {
                    // No more levels — dispatch epilogue.
                    using EpiT = AggregateEpilogueTask<
                        E, TaskPathType, ContinuationIndex,
                        InitialArgsTuple, CurrentArgsPack, ExecutorType>;
                    void* mem = andes::global_malloc(sizeof(EpiT));
                    andes_assert(mem != nullptr,
                                 "AggregateMaterializeLevelTask: epilogue task alloc failed\n");
                    auto* ep = new (mem) EpiT(
                        ctx, task_path_ptr, executor, init_args, guaranteed_first);
                    ep->reducer_ptr        = this->reducer_ptr;
                    ep->future_ptr         = this->future_ptr;
                    ep->carry_ptr          = this->carry_ptr;
                    ep->parent_reducer_ptr = this->parent_reducer_ptr;
                    __threadfence();
                    executor->defer(ep);
                }
            }
        }
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// ── Phase 3 task: epilogue ───────────────────────────────────────────────
//
// Single-thread task. Allocates the result ConcurrentVector, bulk_inits
// from out_buf, frees op_ctx + per-level view arrays + out_buf, queues
// EXTRACT_AGGREGATE_RESULT continuation.

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct AggregateEpilogueTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    AggregateOpContext<E>*              op_ctx;
    CleanTaskPathType*                  task_path_ptr;
    ExecutorType*                       executor;
    CurrentArgsPack                     init_args;
    bool                                guaranteed_first;

    __device__ AggregateEpilogueTask(
        AggregateOpContext<E>* c,
        CleanTaskPathType* tp,
        ExecutorType* exec,
        CurrentArgsPack args,
        bool gf)
        : GpuTaskBase(1u, 1u),
          op_ctx(c),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggregateEpilogueTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggregateEpilogueTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*allocator*/, uint32_t /*round*/,
                        uint64_t /*logical_tid*/, uint32_t /*block_id*/) override {
        AggregateOpContext<E>* ctx = op_ctx;
        DeterministicAggregateMetadata<E>* meta = ctx->meta;
        E* out_buf = ctx->out_buf;
        uint64_t total = ctx->total_leaves;

        void* vec_mem = andes::global_malloc(sizeof(ConcurrentVector<E>));
        andes_assert(vec_mem != nullptr,
                     "AggregateEpilogueTask: ConcurrentVector alloc failed\n");
        auto* vec = new (vec_mem) ConcurrentVector<E>();
        vec->init();
        if (total > 0) {
            vec->bulk_init(out_buf, total);
        }
        meta->vector = vec;
        __threadfence();

        if (out_buf != nullptr) andes::global_free(out_buf);
        // Free per-level view arrays.
        for (uint32_t d = 0; d < AggregateOpContext<E>::MAX_DEPTH; ++d) {
            if (ctx->level_views[d] != nullptr) {
                andes::global_free(ctx->level_views[d]);
            }
        }
        andes::global_free(ctx);

        auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
            make_arg_pack(vec),
            this->reducer_ptr,
            this->future_ptr,
            this->carry_ptr,
            this->parent_reducer_ptr,
            guaranteed_first);
        andes_assert(next_task != nullptr,
                     "AggregateEpilogueTask: continuation alloc failed\n");
        next_task->det_view_array     = nullptr;
        next_task->det_view_slot_idx  = 0;
        next_task->det_subtask_count  = 0;
        next_task->det_subtask_chain  = nullptr;
        next_task->det_aggregate_view = nullptr;
        executor->defer(next_task);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// ── Cascade (Phase 1) implementation ─────────────────────────────────────

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
__device__ inline void aggregate_cascade_finalize(
    DetAggregateView<LeafContrib<E>>*        view,
    DeterministicAggregateMetadata<E>*       meta,
    std::remove_reference_t<TaskPathType>*   task_path_ptr,
    ExecutorType*                            executor,
    CurrentArgsPack                          init_args,
    ReducerMetadataBase*                     reducer_ptr,
    void*                                    future_ptr,
    void*                                    carry_ptr,
    ReducerMetadataBase*                     parent_reducer_ptr,
    bool                                     /*is_first*/,
    bool                                     guaranteed_first,
    uint32_t                                 round)
{
    using SlotT = LeafContrib<E>;
    DetAggregateView<SlotT>* cur_view = view;

    while (true) {
        // Consumer-side fence: paired with each producer's __threadfence
        // + atomicSub on cur_view->pending. All slot writes visible here.
        __threadfence();

        SlotT* slots = cur_view->slots();
        const uint64_t n_slots = cur_view->slot_count();
        uint64_t total = 0;
        for (uint64_t i = 0; i < n_slots; ++i) total += slots[i].count;

        auto* parent_view    = cur_view->parent;
        auto* parent_chain_v = static_cast<AggregateSubtreeChain<E>*>(cur_view->parent_chain);
        auto* parent_slot    = cur_view->parent_slot;
        auto* parent_pending = cur_view->parent_pending;

        if (parent_chain_v != nullptr) {
            *parent_slot = SlotT{agg_tag_view<E>(cur_view), total};
            __threadfence();
            uint32_t prev = atomicSub(&parent_chain_v->pending, 1u);
            if (prev != 1u) return;
            __threadfence();
            auto* gp_view = parent_chain_v->parent_view;
            uint64_t gp_subtree_idx = parent_chain_v->subtree_slot_idx;
            uint64_t chain_total = aggregate_chain_total<E>(parent_chain_v);
            gp_view->slots()[gp_subtree_idx] = SlotT{
                agg_tag_chain<E>(parent_chain_v), chain_total
            };
            atomicOr(&gp_view->has_subtree, 1u);
            __threadfence();
            uint32_t gp_prev = atomicSub(&gp_view->pending, 1u);
            if (gp_prev != 1u) return;
            cur_view = gp_view;
        } else if (parent_view != nullptr) {
            *parent_slot = SlotT{agg_tag_view<E>(cur_view), total};
            __threadfence();
            uint32_t prev = atomicSub(parent_pending, 1u);
            if (prev != 1u) return;
            cur_view = parent_view;
        } else {
            // ROOT — drainer thread sets up op_ctx + out_buf, spawns Phase 2.
            auto* op_ctx = static_cast<AggregateOpContext<E>*>(cur_view->op_ctx);
            andes_assert(op_ctx != nullptr,
                         "aggregate_cascade_finalize: root view has null op_ctx\n");
            cur_view->base_offset = 0;
            op_ctx->total_leaves = total;

            if (total == 0) {
                // Empty result — go straight to epilogue (with no Phase 2 dispatch).
                op_ctx->out_buf = nullptr;
                using EpiT = AggregateEpilogueTask<
                    E, TaskPathType, ContinuationIndex,
                    InitialArgsTuple, CurrentArgsPack, ExecutorType>;
                void* mem = andes::global_malloc(sizeof(EpiT));
                andes_assert(mem != nullptr,
                             "aggregate_cascade_finalize: epilogue alloc failed (empty)\n");
                auto* ep = new (mem) EpiT(
                    op_ctx, task_path_ptr, executor, init_args, guaranteed_first);
                ep->reducer_ptr        = reducer_ptr;
                ep->future_ptr         = future_ptr;
                ep->carry_ptr          = carry_ptr;
                ep->parent_reducer_ptr = parent_reducer_ptr;
                // No level views to traverse — free the root view here since
                // no level task will.
                andes::global_free(cur_view);
                __threadfence();
                executor->defer(ep);
                return;
            }

            // Allocate output buffer.
            void* obm = andes::global_malloc(total * sizeof(E));
            andes_assert(obm != nullptr,
                         "aggregate_cascade_finalize: out_buf alloc failed (total=", total, ")\n");
            op_ctx->out_buf = static_cast<E*>(obm);

            // Spawn level-0 materialize task.
            using MatT = AggregateMaterializeLevelTask<
                E, TaskPathType, ContinuationIndex,
                InitialArgsTuple, CurrentArgsPack, ExecutorType>;
            void* mem = andes::global_malloc(sizeof(MatT));
            andes_assert(mem != nullptr,
                         "aggregate_cascade_finalize: materialize task alloc failed\n");
            auto* mt = new (mem) MatT(
                op_ctx, /*level=*/0u, op_ctx->level_count[0],
                task_path_ptr, executor, init_args, guaranteed_first);
            mt->reducer_ptr        = reducer_ptr;
            mt->future_ptr         = future_ptr;
            mt->carry_ptr          = carry_ptr;
            mt->parent_reducer_ptr = parent_reducer_ptr;
            __threadfence();
            executor->submit(mt, round);
            return;
        }
    }
}

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_JOIN_CUH
