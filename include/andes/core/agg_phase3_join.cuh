// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file agg_phase3_join.cuh
 * @brief Phase 1 cascade + Phase 2 per-level materialize + Phase 3 epilogue
 *        for `deterministic_aggregate` Phase 3 (stride-2 cascade).
 *
 * See agg_phase3.cuh for data structures.
 *
 * Pipeline:
 *
 *   Phase 1 (cascade — signal-only):
 *     leaf -> writes slot (count + tagged) into its node, __threadfence(),
 *             atomicSub(node->pending). If pending hits 0, propagate up by
 *             writing tagged CHILD into parent.slot, atomicSub on
 *             parent_pending or chain pending. Continue until root.
 *     At root: set op->total_elements, allocate op->out_buf, set
 *              root.base_offset = 0, submit AggMaterializeLevelTask<level=0>.
 *
 *   Phase 2 (materialize — D tasks, level-by-level):
 *     AggMaterializeLevelTask<level=L>: n_threads_in_task = op->node_count[L],
 *       block_size = TILE. Each block handles one AggNode at depth L:
 *         - cooperative single-thread exclusive scan over slot.count[K]
 *           into shared / scratch -> slot_offsets[K].
 *         - parallel per-slot dispatch (each thread takes stride-TILE
 *           slots): LEAF/INLINE -> write out_buf; CHILD -> set child
 *           base_offset; CHAIN -> walk chunks, set each chunk-CHILD's
 *           base_offset cumulative within the chain. Free chunks + chain
 *           as we consume them.
 *         - thread 0 frees the node, atomicSubs pending_blocks. The last
 *           block at this level dispatches level L+1 (or epilogue).
 *
 *   Phase 3 (epilogue):
 *     AggEpilogueTask: allocate result CV, bulk_init from out_buf, set
 *                      meta->vector, free out_buf + per-depth node arrays
 *                      + op, queue EXTRACT_AGGREGATE_RESULT continuation.
 */

#ifndef ANDES_AGG_PHASE3_JOIN_CUH
#define ANDES_AGG_PHASE3_JOIN_CUH

#include <andes/core/agg_phase3.cuh>
#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
#include <andes/operations/reduce.cuh>  // DeterministicAggregateMetadata
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <cstdint>

namespace andes {

#ifdef ANDES_PHASE3_TIMING
// Read the GPU-wide global timer (nanoseconds), consistent across all
// SMs unlike `clock64()`. Used so phase markers printed from blocks on
// different SMs are comparable.
__device__ inline unsigned long long phase3_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif

// Forward declarations.
template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct AggMaterializeLevelTask;

template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct AggEpilogueTask;

// ── Cascade (Phase 1) ────────────────────────────────────────────────────
//
// Walks UP from `node` after its `pending` drained to 0. Propagates a
// tagged CHILD into parent slot (or chain chunk). Stops when the cascade
// up reaches root, at which point the level-0 materialize task is spawned.

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
__device__ inline void agg_cascade_up(
    AggNode<E>*                              node,
    std::remove_reference_t<TaskPathType>*   task_path_ptr,
    ExecutorType*                            executor,
    CurrentArgsPack                          init_args,
    ReducerMetadataBase*                     reducer_ptr,
    void*                                    future_ptr,
    void*                                    carry_ptr,
    ReducerMetadataBase*                     parent_reducer_ptr,
    bool                                     guaranteed_first,
    uint32_t                                 round)
{
    AggNode<E>* cur = node;
    while (true) {
        __threadfence();

        // Sum slot counts → total_elements for this node.
        const uint64_t K = cur->fanout;
        AggSlot<E>* slots = cur->slots();
        uint64_t total = 0;
        for (uint64_t i = 0; i < K; ++i) total += slots[i].count;
        cur->total_elements = total;

        AggNode<E>*  parent       = cur->parent;
        AggSlot<E>*  parent_slot  = cur->parent_slot;
        uint32_t*    parent_pend  = cur->parent_pending;
        AggChain<E>* parent_chain = cur->parent_chain;

        if (parent_chain != nullptr) {
            // Cascading into a chain chunk slot.
            *parent_slot = AggSlot<E>{total, agg_pack_child<E>(cur)};
            __threadfence();
            uint32_t prev = atomicSub(&parent_chain->pending, 1u);
            if (prev != 1u) return;
            // Chain just drained. Total it and write a tagged-CHAIN slot
            // into the body's parent node at the chain's subtree slot
            // position.
            __threadfence();
            AggNode<E>*  gp_node = parent_chain->parent_node;
            const uint32_t gp_slot_idx = parent_chain->parent_slot_idx;
            const uint64_t chain_total = agg_chain_total<E>(parent_chain);
            parent_chain->total_elements = chain_total;
            gp_node->slots()[gp_slot_idx] = AggSlot<E>{
                chain_total, agg_pack_chain<E>(parent_chain)
            };
            __threadfence();
            uint32_t gp_prev = atomicSub(&gp_node->pending, 1u);
            if (gp_prev != 1u) return;
            cur = gp_node;
        } else if (parent != nullptr) {
            *parent_slot = AggSlot<E>{total, agg_pack_child<E>(cur)};
            __threadfence();
            uint32_t prev = atomicSub(parent_pend, 1u);
            if (prev != 1u) return;
            cur = parent;
        } else {
            // ROOT — set up Phase 2 dispatch.
            AggOp<E>* op = cur->op;
            andes_assert(op != nullptr, "agg_cascade_up: root node has null op\n");
            op->total_elements = total;
            cur->base_offset = 0;

            if (total == 0) {
                // Empty result — go directly to epilogue.
                op->out_buf = nullptr;
                using EpiT = AggEpilogueTask<
                    E, TaskPathType, ContinuationIndex,
                    InitialArgsTuple, CurrentArgsPack, ExecutorType>;
                void* mem = andes::global_malloc(sizeof(EpiT));
                andes_assert(mem != nullptr,
                             "agg_cascade_up: epilogue alloc failed (empty)\n");
                auto* ep = new (mem) EpiT(op, task_path_ptr, executor,
                                          init_args, guaranteed_first);
                ep->reducer_ptr        = reducer_ptr;
                ep->future_ptr         = future_ptr;
                ep->carry_ptr          = carry_ptr;
                ep->parent_reducer_ptr = parent_reducer_ptr;
                andes::global_free(cur);
                __threadfence();
                executor->defer(ep);
                return;
            }

            // Allocate output buffer.
            void* obm = andes::global_malloc(total * sizeof(E));
            andes_assert(obm != nullptr,
                         "agg_cascade_up: out_buf alloc failed (total=", total, ")\n");
            op->out_buf = static_cast<E*>(obm);

            // Submit level-0 materialize task.
            using MatT = AggMaterializeLevelTask<
                E, TaskPathType, ContinuationIndex,
                InitialArgsTuple, CurrentArgsPack, ExecutorType>;
            void* mem = andes::global_malloc(sizeof(MatT));
            andes_assert(mem != nullptr,
                         "agg_cascade_up: materialize task alloc failed\n");
            auto* mt = new (mem) MatT(op, /*level=*/0u, op->node_count[0],
                                      task_path_ptr, executor,
                                      init_args, guaranteed_first);
            mt->reducer_ptr        = reducer_ptr;
            mt->future_ptr         = future_ptr;
            mt->carry_ptr          = carry_ptr;
            mt->parent_reducer_ptr = parent_reducer_ptr;
            __threadfence();
#ifdef ANDES_PHASE3_TIMING
            // End of cascade-up = end of the leaf-write+cascade phase.
            // Printed by the single root-thread that gets here. Also
            // emit first/last leaf timestamps so we can split the write
            // phase into pre-leaf setup / leaf execution / cascade-up.
            printf("PHASE3_TIMING WRITE_END clock=%llu max_depth=%u total=%llu first_leaf_ns=%llu last_leaf_ns=%llu\n",
                   phase3_now_ns(),
                   (unsigned)op->max_depth,
                   (unsigned long long)total,
                   op->first_leaf_ns,
                   op->last_leaf_ns);
#endif
            executor->submit(mt, round);
            return;
        }
    }
}

// ── Phase 2: per-level materialize ───────────────────────────────────────

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct AggMaterializeLevelTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;
    // Warp-sized task team: one warp materialises one AggNode. With 8
    // warps per CUDA block (blockDim 256 / TILE 32), 8 nodes are processed
    // in parallel per CUDA block — vs the previous serial-per-node loop,
    // which left 232 of 256 threads idle whenever K (slots/node) was
    // small (K=24 at the inner level dominated Mat L2 at ~60 ms).
    static constexpr uint32_t TILE = 32u;

    AggOp<E>*           op;
    uint32_t            level;
    uint32_t            n_nodes_at_level;
    uint32_t            pending_warps;
    uint32_t            started_warps;   // first-to-start detector for MAT_START print
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ AggMaterializeLevelTask(
        AggOp<E>* o, uint32_t lvl, uint32_t n_nodes,
        CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase(n_nodes, TILE),
          op(o), level(lvl), n_nodes_at_level(n_nodes),
          pending_warps(n_nodes),
          started_warps(0u),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggMaterializeLevelTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggMaterializeLevelTask*>(base)->run(allocator, round, tid, block_id);
    }

    // Walk a single CHAIN slot (variable count), setting per-chunk-CHILD
    // base offsets + freeing chunks. Single-lane work — only called from
    // the active lane that owns the slot, so no warp cooperation needed.
    __device__ static void process_chain_slot(
        AggSlot<E> s, uint64_t slot_off)
    {
        AggChain<E>* chain = reinterpret_cast<AggChain<E>*>(agg_slot_untagged_ptr<E>(s));
        AggChunk<E>* cur = chain->head;
        uint32_t ci = 0;
        const uint32_t cn = chain->count;
        uint64_t cum = 0;
        while (cur != nullptr && ci < cn) {
            uint32_t in_chunk = cn - ci;
            if (in_chunk > AggChunk<E>::CAPACITY) in_chunk = AggChunk<E>::CAPACITY;
            for (uint32_t k = 0; k < in_chunk; ++k) {
                const AggSlot<E>& cs = cur->slots[k];
                if (cs.count == 0) continue;
                if (agg_slot_kind<E>(cs) == AGG_KIND_CHILD) {
                    AggNode<E>* csub = reinterpret_cast<AggNode<E>*>(
                        agg_slot_untagged_ptr<E>(cs));
                    csub->base_offset = slot_off + cum;
                    __threadfence();
                }
                cum += cs.count;
            }
            ci += in_chunk;
            auto* next = cur->next;
            andes::global_free(cur);
            cur = next;
        }
        andes::global_free(chain);
    }

    // Apply a single slot's materialisation work given its absolute
    // output offset (= node.base_offset + slot_exclusive_prefix).
    __device__ void process_slot(AggSlot<E> s, uint64_t slot_off) {
        const uint64_t c = s.count;
        if (c == 0) return;
        const uint64_t kind = agg_slot_kind<E>(s);
        if (kind == AGG_KIND_INLINE) {
            op->out_buf[slot_off] = agg_unpack_inline_p3<E>(s.tagged);
        } else if (kind == AGG_KIND_LEAF) {
            E* src = static_cast<E*>(agg_slot_untagged_ptr<E>(s));
            for (uint64_t j = 0; j < c; ++j) op->out_buf[slot_off + j] = src[j];
            if (src != nullptr) andes::global_free(src);
        } else if (kind == AGG_KIND_CHILD) {
            AggNode<E>* sub = reinterpret_cast<AggNode<E>*>(agg_slot_untagged_ptr<E>(s));
            sub->base_offset = slot_off;
            __threadfence();
        } else if (kind == AGG_KIND_CHAIN) {
            process_chain_slot(s, slot_off);
        }
    }

    // Warp-cooperative process_node. Each lane handles slot indices
    // (lane, lane + 32, lane + 64, ...). For K ≤ 32 (the common case at
    // the inner level), each lane owns at most one slot and the warp
    // does a single exclusive scan in registers — no smem, no global
    // scratch. For K > 32 we run multiple scan passes and carry a
    // running base across passes.
    //
    // Templated on the tile type so cg::tiled_partition<32>(block)'s
    // returned type (which carries the parent in its template parameter
    // list) matches without a conversion.
    template<typename Warp>
    __device__ void process_node_warp(
        uint32_t my_idx,
        uint32_t lane,
        Warp& warp)
    {
        if (my_idx >= n_nodes_at_level) return;

        // Lane 0 reads the node header; broadcast to all 32 lanes via shfl.
        AggNode<E>* node = nullptr;
        if (lane == 0) {
            node = agg_node_at<E>(op, level, my_idx);
        }
        unsigned long long node_addr =
            warp.shfl(reinterpret_cast<unsigned long long>(node), 0);
        node = reinterpret_cast<AggNode<E>*>(node_addr);
        AggSlot<E>* slots = node->slots();
        const uint64_t K    = node->fanout;
        const uint64_t base = node->base_offset;

        // Per-pass exclusive scan across the warp. `running_base` is
        // the cumulative slot-prefix from earlier passes; lane 0
        // updates it after each pass.
        uint64_t running_base = base;
        for (uint64_t pass_start = 0; pass_start < K; pass_start += TILE) {
            const uint64_t i = pass_start + lane;
            const bool in_range = (i < K);

            // Per-lane slot read.
            AggSlot<E> s{0, 0};
            if (in_range) s = slots[i];

            // Warp exclusive scan over `count`.
            const uint64_t my_cnt = s.count;
            const uint64_t excl =
                cooperative_groups::exclusive_scan(warp, my_cnt, cooperative_groups::plus<uint64_t>());
            const uint64_t my_off = running_base + excl;

            if (in_range) {
                process_slot(s, my_off);
            }

            // Advance running_base by this pass's inclusive total (last
            // lane's excl + cnt). Broadcast via shfl(31).
            const uint64_t inc_last_lane = excl + my_cnt;
            const uint64_t pass_total = warp.shfl(inc_last_lane, 31);
            running_base += pass_total;
        }

        warp.sync();

        if (lane == 0) {
#ifndef ANDES_PHASE3_SKIP_NODE_FREE
            andes::global_free(node);
#endif
        }
    }

    __device__ bool run(smem_allocator /*alloc*/, uint32_t /*round*/,
                        uint64_t logical_tid, uint32_t lane) override {
        namespace cg = cooperative_groups;
        auto warp = cg::tiled_partition<32>(cg::this_thread_block());

        const uint32_t my_idx = static_cast<uint32_t>(logical_tid);

#ifdef ANDES_PHASE3_TIMING
        if (lane == 0) {
            uint32_t started_prev = atomicAdd(&started_warps, 1u);
            if (started_prev == 0u) {
                printf("PHASE3_TIMING MAT_START level=%u clock=%llu n_nodes=%u n_warps=%u\n",
                       (unsigned)level,
                       phase3_now_ns(),
                       (unsigned)n_nodes_at_level,
                       (unsigned)n_nodes_at_level);
            }
        }
#endif

        process_node_warp(my_idx, lane, warp);

        // ONCE per warp-task: decrement pending; last one dispatches
        // the next level (or epilogue).
        if (lane == 0) {
            __threadfence();
            uint32_t prev = atomicSub(&pending_warps, 1u);
            if (prev == 1u) {
#ifdef ANDES_PHASE3_TIMING
                printf("PHASE3_TIMING MAT_END level=%u clock=%llu\n",
                       (unsigned)level,
                       phase3_now_ns());
#endif
                __threadfence();
                AggOp<E>* o = op;
                const uint32_t next_level = level + 1u;
                if (next_level < AggOp<E>::MAX_DEPTH &&
                    next_level <= o->max_depth &&
                    o->node_count[next_level] > 0u)
                {
                    using NextT = AggMaterializeLevelTask<
                        E, TaskPathType, ContinuationIndex,
                        InitialArgsTuple, CurrentArgsPack, ExecutorType>;
                    void* mem = andes::global_malloc(sizeof(NextT));
                    andes_assert(mem != nullptr,
                                 "AggMaterializeLevelTask: next-level alloc failed\n");
                    auto* nt = new (mem) NextT(
                        o, next_level, o->node_count[next_level],
                        task_path_ptr, executor, init_args, guaranteed_first);
                    nt->reducer_ptr        = this->reducer_ptr;
                    nt->future_ptr         = this->future_ptr;
                    nt->carry_ptr          = this->carry_ptr;
                    nt->parent_reducer_ptr = this->parent_reducer_ptr;
                    __threadfence();
                    executor->defer(nt);
                } else {
                    using EpiT = AggEpilogueTask<
                        E, TaskPathType, ContinuationIndex,
                        InitialArgsTuple, CurrentArgsPack, ExecutorType>;
                    void* mem = andes::global_malloc(sizeof(EpiT));
                    andes_assert(mem != nullptr,
                                 "AggMaterializeLevelTask: epilogue alloc failed\n");
                    auto* ep = new (mem) EpiT(
                        o, task_path_ptr, executor, init_args, guaranteed_first);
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

// ── Phase 3 epilogue ────────────────────────────────────────────────────

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct AggEpilogueTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    AggOp<E>*           op;
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ AggEpilogueTask(
        AggOp<E>* o, CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase(1u, 1u),
          op(o), task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggEpilogueTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggEpilogueTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*alloc*/, uint32_t /*round*/,
                        uint64_t /*logical_tid*/, uint32_t /*block_id*/) override {
#ifdef ANDES_PHASE3_TIMING
        printf("PHASE3_TIMING EPI_START clock=%llu\n",
               phase3_now_ns());
#endif
        E* out_buf = op->out_buf;
        const uint64_t total = op->total_elements;
        auto* meta = reinterpret_cast<DeterministicAggregateMetadata<E>*>(op->meta);

        // out_buf already holds the entire result in absolute-index
        // order — just wrap it in a DetAggResult and hand to the
        // continuation. No bulk_init / CV directory growth (that was
        // ~1 s on the 25 M nested path). Both out_buf and the DetAggResult
        // are released via defer_free(counter=1) at the bottom of this
        // task: that lets the continuation transform read them in round
        // R+1 and the drain reclaim them at end of R+1.
        void* vec_mem = andes::global_malloc(sizeof(DetAggResult<E>));
        andes_assert(vec_mem != nullptr, "AggEpilogueTask: DetAggResult alloc failed\n");
        auto* vec = new (vec_mem) DetAggResult<E>{out_buf, total};
        meta->vector = vec;
        __threadfence();

        // Free every published chunk in the 2-level registry. Only
        // chunks covering [0, ceil(node_count/CAPACITY)) need walking;
        // the rest are guaranteed null.
        for (uint32_t d = 0; d < AggOp<E>::MAX_DEPTH; ++d) {
            const uint32_t n = op->node_count[d];
            if (n == 0u) continue;
            const uint32_t n_chunks =
                (n + AggLevelChunk<E>::CAPACITY - 1u) / AggLevelChunk<E>::CAPACITY;
            for (uint32_t c = 0; c < n_chunks; ++c) {
                AggLevelChunk<E>* chunk = op->chunks_array[d][c];
                if (chunk != nullptr) andes::global_free(chunk);
            }
        }
        andes::global_free(op);

        auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
            make_arg_pack(vec),
            this->reducer_ptr,
            this->future_ptr,
            this->carry_ptr,
            this->parent_reducer_ptr,
            guaranteed_first);
        andes_assert(next_task != nullptr,
                     "AggEpilogueTask: continuation alloc failed\n");
        next_task->det_view_array     = nullptr;
        next_task->det_view_slot_idx  = 0;
        next_task->det_subtask_count  = 0;
        next_task->det_subtask_chain  = nullptr;
        next_task->det_aggregate_view = nullptr;
        executor->defer(next_task);

        // Same lifetime story as Phase 1 / Phase 2: vec backs the
        // continuation's read of the result in R+1; out_buf holds the
        // actual data. Counter=1 releases them at end of R+1.
        if (out_buf != nullptr) executor->defer_free(static_cast<void*>(out_buf), 1u);
        executor->defer_free(static_cast<void*>(vec), 1u);
#ifdef ANDES_PHASE3_TIMING
        printf("PHASE3_TIMING EPI_END clock=%llu total=%llu\n",
               phase3_now_ns(),
               (unsigned long long)total);
#endif
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

}  // namespace andes

#endif  // ANDES_AGG_PHASE3_JOIN_CUH
