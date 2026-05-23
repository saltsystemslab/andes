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
    static constexpr uint32_t TILE = 256;
    // Pack multiple AggNodes into each CUDA block so we amortise the
    // per-block Andes task-framework overhead. 1 M nodes / 8 nodes per
    // block = 125 K blocks instead of 1 M.
    static constexpr uint32_t NODES_PER_BLOCK = 8u;

    AggOp<E>*           op;
    uint32_t            level;
    uint32_t            n_nodes_at_level;
    uint32_t            pending_blocks;
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ AggMaterializeLevelTask(
        AggOp<E>* o, uint32_t lvl, uint32_t n_nodes,
        CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase((n_nodes + NODES_PER_BLOCK - 1u) / NODES_PER_BLOCK, TILE),
          op(o), level(lvl), n_nodes_at_level(n_nodes),
          pending_blocks((n_nodes + NODES_PER_BLOCK - 1u) / NODES_PER_BLOCK),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggMaterializeLevelTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggMaterializeLevelTask*>(base)->run(allocator, round, tid, block_id);
    }

    // Process ONE node, given its index. Caller is the whole block; all
    // threads must enter together (my_idx is uniform across the block
    // because all threads share the same logical_tid + node-in-block
    // offset, so the in-range check below is control-flow-uniform and
    // doesn't deadlock the __syncthreads barriers).
    __device__ void process_node(smem_allocator& alloc, uint32_t my_idx, uint32_t t) {
        if (my_idx >= n_nodes_at_level) return;

        // Hoist the node lookup + per-node header reads to thread 0
        // and broadcast via __shared__. With the 2-level array,
        // agg_node_at is O(1), but every thread of the block looking
        // it up still costs 256 redundant loads — broadcasting is
        // cheaper.
        __shared__ AggNode<E>* node_s;
        __shared__ AggSlot<E>* slots_s;
        __shared__ uint64_t    K_s;
        __shared__ uint64_t    base_s;
        if (t == 0) {
            node_s  = agg_node_at<E>(op, level, my_idx);
            slots_s = node_s->slots();
            K_s     = node_s->fanout;
            base_s  = node_s->base_offset;
        }
        __syncthreads();
        AggNode<E>* node      = node_s;
        AggSlot<E>* slots     = slots_s;
        const uint64_t K      = K_s;
        const uint64_t base   = base_s;

        // Compute slot_offsets[K] in scratch memory by thread 0, then
        // broadcast the pointer via a single __shared__ slot (same
        // pattern as DeterministicJoinTask in det_reduce_join.cuh — a
        // tiny static smem footprint of sizeof(void*) per template).
        //
        // We pick smem (via the executor's per-block allocator) when
        // K*8 fits the executor's smem budget, otherwise fall back to
        // gallatin. Falling back is necessary because smem_allocator::
        // allocate() spins forever if asked for more bytes than the
        // budget — and the budget can be as low as 8 KB on tests that
        // don't override EXECUTOR_SMEM_SIZE_DEFAULT (K=2048 needs 16KB).
        __shared__ uint64_t* slot_offsets_ptr;
        __shared__ bool      slot_offsets_in_smem;
        if (t == 0) {
            const uint32_t need = static_cast<uint32_t>(K * sizeof(uint64_t));
            const uint32_t smem_cap = alloc.memory[1] - alloc.memory[0];
            if (need + 16u <= smem_cap) {
                slot_offsets_ptr = static_cast<uint64_t*>(alloc.allocate(need));
                slot_offsets_in_smem = true;
            } else {
                slot_offsets_ptr = static_cast<uint64_t*>(andes::global_malloc(need));
                slot_offsets_in_smem = false;
            }
            uint64_t off = 0;
            for (uint64_t i = 0; i < K; ++i) {
                slot_offsets_ptr[i] = off;
                off += slots[i].count;
            }
        }
        __syncthreads();
        uint64_t* slot_offsets = slot_offsets_ptr;

        // Parallel per-slot dispatch.
        for (uint64_t i = t; i < K; i += TILE) {
            const AggSlot<E>& s = slots[i];
            const uint64_t c = s.count;
            if (c == 0) continue;
            const uint64_t slot_off = base + slot_offsets[i];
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
                AggChain<E>* chain = reinterpret_cast<AggChain<E>*>(agg_slot_untagged_ptr<E>(s));
                // Walk chunks, set each CHILD's base_offset, free chunks + chain.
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
        }
        __syncthreads();

        // Free this node's transient memory.
        if (t == 0) {
            if (!slot_offsets_in_smem) andes::global_free(slot_offsets);
            andes::global_free(node);
        }
    }  // end process_node

    __device__ bool run(smem_allocator alloc, uint32_t /*round*/,
                        uint64_t logical_tid, uint32_t block_id) override {
        const uint32_t t = block_id;
        const uint32_t base_idx =
            static_cast<uint32_t>(logical_tid) * NODES_PER_BLOCK;

        // Each block walks its assigned slice of nodes serially. base_idx
        // is uniform across the block (all 256 threads have the same
        // logical_tid), so the in-range check inside process_node is
        // control-flow-uniform and the __syncthreads barriers don't deadlock.
        #pragma unroll 1
        for (uint32_t n = 0; n < NODES_PER_BLOCK; ++n) {
            process_node(alloc, base_idx + n, t);
        }

        // ONCE per block: decrement pending_blocks; the last block to
        // finish dispatches the next level (or epilogue).
        if (t == 0) {
            __threadfence();
            uint32_t prev = atomicSub(&pending_blocks, 1u);
            if (prev == 1u) {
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
        E* out_buf = op->out_buf;
        const uint64_t total = op->total_elements;
        auto* meta = reinterpret_cast<DeterministicAggregateMetadata<E>*>(op->meta);

        // out_buf already holds the entire result in absolute-index
        // order — just wrap it in a DetAggResult and hand to the
        // continuation. No bulk_init / CV directory growth (that was
        // ~1 s on the 25 M nested path). out_buf is retained as the
        // result data and reclaimed at executor teardown via the
        // framework allocation registry.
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
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

}  // namespace andes

#endif  // ANDES_AGG_PHASE3_JOIN_CUH
