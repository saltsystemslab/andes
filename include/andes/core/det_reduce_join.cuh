// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file det_reduce_join.cuh
 * @brief Parallel ordered fold for `deterministic_reduce`, with cascading
 *        across nested DetView<T> spawn sites.
 *
 * A DeterministicJoinTask folds one DetView<T>'s slot array into a single
 * value via a deterministic block-local tree reduction. When the final pass
 * completes:
 *   - if the view has a parent: write the fold into the parent's slot,
 *     atomicSub the parent's pending counter, and (if pending hits 0)
 *     spawn another JoinTask on the parent;
 *   - if the view is root (parent == nullptr): write the fold directly into
 *     the reducer metadata's accumulator and submit EXTRACT_REDUCER_RESULT.
 *
 * Determinism contract:
 *   - Tile size is fixed (TILE = 256). Each pass partitions the slot range
 *     into TILE-sized tiles, each tile-folded by the manual interleaved-
 *     addressing reduction in shared memory. Parenthesization is purely
 *     a function of fanout, not scheduling.
 *   - For associative combines this equals a serial left-fold.
 *   - For non-associative combines (e.g. float +) it is bitwise-stable
 *     across runs but differs from a serial fold by tree shape.
 *
 * The cascade through `parent_slot`/`parent_pending` works because body and
 * subtree slots are distinct in DetView's layout (slot 2k vs 2k+1), so the
 * combine-into-slot at the parent never races.
 */

#ifndef ANDES_DET_REDUCE_JOIN_CUH
#define ANDES_DET_REDUCE_JOIN_CUH

#include <andes/core/task_base.cuh>
#include <andes/core/det_reduce_view.cuh>
#include <andes/operations/reduce.cuh>     // DeterministicReducerMetadata<R>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>

namespace andes {

/**
 * @brief One pass of the deterministic-reduce join.
 *
 * `slots_in` is the array being folded; `slots_out` holds one partial per
 * TILE-sized tile. When `n_out > 1`, a follow-on JoinTask runs on
 * `slots_out`. When `n_out == 1`, the single partial is the fold of the
 * input view, and it cascades up to the parent via DetView's parent_slot /
 * parent_pending, or commits to the reducer accumulator at the root.
 *
 * @tparam ReducerType        User reducer (LambdaReducer / ReducerWrapper).
 * @tparam TaskPathType       Originating flow's TaskPath — for spawning the
 *                            EXTRACT_REDUCER_RESULT continuation at root.
 * @tparam ContinuationIndex  Flow index of EXTRACT_REDUCER_RESULT (the op
 *                            immediately after DETERMINISTIC_REDUCE).
 * @tparam InitialArgsTuple   Initial flow args (template currying).
 * @tparam CurrentArgsPack    Runtime ArgPack at the DETERMINISTIC_REDUCE site;
 *                            the FlowTask constructor for the continuation
 *                            requires a matching ArgPack instance even though
 *                            EXTRACT_REDUCER_RESULT ignores its args.
 * @tparam ExecutorType       Concrete executor type.
 */
template<typename ReducerType,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct DeterministicJoinTask : GpuTaskBase {
    using value_type = typename ReducerType::value_type;
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    static constexpr uint32_t TILE = 256;

    /// Inline-fold threshold for the cascade walk. Views with this many slots
    /// or fewer get folded sequentially in `fold_view_or_spawn` instead of via
    /// a separate JoinTask kernel launch. Tuned so that small recurse spawn
    /// sites (fanout 1–16 → 2–32 slots) and small for_each fanouts hit the
    /// inline path. Above this, parallel tile-fold pays off vs sequential.
    static constexpr uint64_t INLINE_FOLD_THRESHOLD = 32;

    DetView<value_type>* view;      ///< the DetView being folded; freed at the end of the terminal pass
    value_type* slots_in;            ///< slot array we're reading; first pass: view->slots(); later passes: previous partials
    value_type* slots_out;           ///< partials array we write to this pass
    uint64_t n_in;
    uint64_t n_out;
    bool slots_in_is_view_storage;   ///< true on the first pass — slots_in lives inside view's allocation, freed via the view
    bool body_only_stride;           ///< first pass with `has_subtree==0` only: read body slots
                                     ///< (stride 2) so we skip the identity-only subtree
                                     ///< slots. Always false for subsequent passes.
    DeterministicReducerMetadata<ReducerType>* meta;
    CleanTaskPathType* task_path_ptr;
    ExecutorType* executor;
    CurrentArgsPack init_args;
    bool guaranteed_first;
    uint32_t pending_partials;

    __device__ DeterministicJoinTask(DetView<value_type>* v,
                                      value_type* in, value_type* out,
                                      uint64_t nin, uint64_t nout,
                                      bool in_is_view_storage,
                                      bool body_only,
                                      DeterministicReducerMetadata<ReducerType>* m,
                                      CleanTaskPathType* tp,
                                      ExecutorType* exec,
                                      CurrentArgsPack ia,
                                      bool gf)
        : GpuTaskBase(static_cast<uint32_t>(nout), TILE),
          view(v), slots_in(in), slots_out(out), n_in(nin), n_out(nout),
          slots_in_is_view_storage(in_is_view_storage),
          body_only_stride(body_only),
          meta(m),
          task_path_ptr(tp), executor(exec),
          init_args(ia), guaranteed_first(gf),
          pending_partials(static_cast<uint32_t>(nout))
    {
        run_direct = &run_trampoline;
    }

    static __device__ bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<DeterministicJoinTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator allocator, uint32_t round,
                        uint64_t logical_tid, uint32_t block_id) override {
        if (logical_tid >= n_out) return true;

        // Manual interleaved-addressing tree reduction in shared memory.
        // Strict left-leaning parenthesization preserves slot-index order
        // for non-commutative associative combines. With `body_only_stride`,
        // we read `slots_in[idx * 2]` to skip identity-only subtree slots —
        // n_in is set to `view->fanout` (not slot_count) in that case.
        //
        // tile_buf lives in DYNAMIC smem (allocated via smem_allocator), not
        // static __shared__. Static __shared__ on this array would land in
        // process_tasks_kernel's per-block smem requirement, and with several
        // DeterministicJoinTask template instantiations per test TU the total
        // crosses Blackwell sm_120's 48 KB default cap and the CDP launch
        // fails with cudaErrorInvalidConfiguration. One pointer in static
        // __shared__ keeps the static budget at sizeof(void*) per template.
        __shared__ value_type* tile_buf;
        if (block_id == 0) {
            tile_buf = static_cast<value_type*>(
                allocator.allocate(TILE * sizeof(value_type)));
        }
        __syncthreads();

        uint64_t slot_idx = logical_tid * TILE + block_id;
        uint64_t access_idx = body_only_stride ? (slot_idx * SLOTS_PER_CHILD) : slot_idx;
        tile_buf[block_id] = (slot_idx < n_in) ? slots_in[access_idx]
                                               : ReducerType::default_value();
        __syncthreads();

        #pragma unroll
        for (uint32_t stride = 1; stride < TILE; stride *= 2) {
            uint32_t partner = block_id + stride;
            bool active = ((block_id & ((stride << 1) - 1u)) == 0u) && (partner < TILE);
            if (active) {
                tile_buf[block_id] = ReducerType::combine(tile_buf[block_id], tile_buf[partner]);
            }
            __syncthreads();
        }

        if (block_id != 0) return true;

        // One representative per tile writes its partial.
        slots_out[logical_tid] = tile_buf[0];
        __threadfence();

        uint32_t prev = atomicSub(&pending_partials, 1u);
        if (prev != 1u) return true;

        // Last writer for this pass owns the cleanup + cascade decision.
        if (slots_in_is_view_storage) {
            // slots_in is the storage inside `view`. Freeing the view also
            // frees those slots; do not free slots_in separately.
        } else {
            andes::global_free(slots_in);
        }

        // Decide between another parallel pass and inline-folding the
        // partials right here. Small follow-on passes (n_out ≤
        // INLINE_FOLD_THRESHOLD) are cheaper folded sequentially than
        // re-launched as a sparsely-occupied kernel.
        value_type fold;
        if (n_out > INLINE_FOLD_THRESHOLD) {
            uint64_t next_n_in  = n_out;
            uint64_t next_n_out = (next_n_in + TILE - 1) / TILE;
            void* mem = andes::global_malloc(next_n_out * sizeof(value_type));
            andes_assert(mem != nullptr,
                         "DeterministicJoinTask: failed to allocate intra-view partials (next_n_out=", next_n_out, ")\n");
            auto* next_partials = static_cast<value_type*>(mem);

            using SelfTask = DeterministicJoinTask;
            void* task_mem = andes::global_malloc(sizeof(SelfTask));
            andes_assert(task_mem != nullptr,
                         "DeterministicJoinTask: failed to allocate intra-view follow-on task\n");
            auto* next_task = new (task_mem) SelfTask(
                view,
                /*slots_in*/             slots_out,
                /*slots_out*/            next_partials,
                /*n_in*/                 next_n_in,
                /*n_out*/                next_n_out,
                /*in_is_view_storage*/   false,
                /*body_only*/            false,
                meta, task_path_ptr, executor, init_args, guaranteed_first);

            next_task->reducer_ptr        = this->reducer_ptr;
            next_task->future_ptr         = this->future_ptr;
            next_task->carry_ptr          = this->carry_ptr;
            next_task->parent_reducer_ptr = this->parent_reducer_ptr;
            next_task->is_first           = this->is_first;
            next_task->n_threads_in_task  = static_cast<uint32_t>(next_n_out);

            __threadfence();
            executor->submit(next_task, round);
            return true;
        }

        if (n_out == 1) {
            fold = slots_out[0];
        } else {
            // Sequential fold of the small partials array (slot-index order).
            fold = ReducerType::default_value();
            for (uint64_t i = 0; i < n_out; ++i) {
                fold = ReducerType::combine(fold, slots_out[i]);
            }
        }
        andes::global_free(slots_out);

        // Capture parent info before freeing view.
        DetView<value_type>* parent = view->parent;
        SubtreeChain<value_type>* parent_chain = view->parent_chain;
        value_type* parent_slot = view->parent_slot;
        uint32_t*   parent_pending = view->parent_pending;
        andes::global_free(view);

        if (parent_slot == nullptr) {
            // Root: commit directly to the reducer accumulator and spawn
            // EXTRACT_REDUCER_RESULT. No combine needed — root has no
            // pre-existing partial.
            meta->reducer.accumulator = fold;
            __threadfence();

            auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                init_args,
                this->reducer_ptr,
                this->future_ptr,
                this->carry_ptr,
                this->parent_reducer_ptr,
                guaranteed_first);
            andes_assert(next_task != nullptr,
                         "DeterministicJoinTask: failed to allocate EXTRACT_REDUCER_RESULT continuation\n");
            inherit_det_view(next_task);
            executor->defer(next_task);
            return true;
        }

        // Non-root: merge into parent's slot. The parent slot may already
        // hold a body value written by the spawning task; combine in.
        // Reads/writes here are single-thread (one per terminal pass), so
        // a plain combine + store is safe. When the parent slot lives in
        // a DetView (not a chain), flag the parent so its eventual fold
        // iterates subtree slots — sub-DetView cascades always land in a
        // subtree slot of the parent view.
        *parent_slot = ReducerType::combine(*parent_slot, fold);
        if (parent_chain == nullptr) {
            atomicOr(&parent->has_subtree, 1u);
        }
        __threadfence();

        andes_assert(parent_pending != nullptr,
                     "DeterministicJoinTask: non-root view has null parent_pending\n");
        uint32_t parent_prev = atomicSub(parent_pending, 1u);

        if (parent_prev == 1u) {
            if (parent_chain != nullptr) {
                // We cascaded into a SubtreeChain. Drain its body-token + per-call
                // contributions inline and continue the cascade.
                drain_chain_then_cascade(parent_chain,
                                          meta, task_path_ptr, executor, init_args,
                                          guaranteed_first, round,
                                          this->reducer_ptr, this->future_ptr,
                                          this->carry_ptr, this->parent_reducer_ptr,
                                          this->is_first);
            } else {
                // Parent is a DetView — fold it inline if small, else launch a
                // JoinTask. Cascade walks up further from inside the helper.
                fold_view_or_spawn(parent,
                                    meta, task_path_ptr, executor, init_args,
                                    guaranteed_first, round,
                                    this->reducer_ptr, this->future_ptr,
                                    this->carry_ptr, this->parent_reducer_ptr,
                                    this->is_first);
            }
        }
        return true;
    }

    /// Drain a settled `SubtreeChain` inline (single-thread fold of its
    /// chunked slots in insertion order), write the result into the
    /// grandparent's subtree slot, atomicSub the grandparent's pending
    /// counter, and — if we're the last writer there — continue the cascade
    /// via `fold_view_or_spawn`. Frees the chain + chunks along the way.
    /// All `chain->pending` decrements must already have settled (caller is
    /// the last writer) before calling this.
    static __device__ void drain_chain_then_cascade(
        SubtreeChain<value_type>* chain,
        DeterministicReducerMetadata<ReducerType>* meta,
        CleanTaskPathType* task_path_ptr,
        ExecutorType* executor,
        CurrentArgsPack init_args,
        bool guaranteed_first,
        uint32_t round,
        ReducerMetadataBase* reducer_ptr, void* future_ptr, void* carry_ptr,
        ReducerMetadataBase* parent_reducer_ptr, bool is_first)
    {
        value_type acc = chain->identity;
        uint32_t total = chain->count;
        SubtreeChunk<value_type>* cur = chain->head;
        uint32_t i = 0;
        while (cur != nullptr && i < total) {
            uint32_t in_chunk = total - i;
            if (in_chunk > SubtreeChunk<value_type>::CAPACITY) {
                in_chunk = SubtreeChunk<value_type>::CAPACITY;
            }
            for (uint32_t k = 0; k < in_chunk; ++k) {
                acc = ReducerType::combine(acc, cur->slots[k]);
            }
            i += in_chunk;
            auto* next_chunk = cur->next;
            andes::global_free(cur);
            cur = next_chunk;
        }
        DetView<value_type>* gp_view = chain->parent_view;
        uint64_t gp_subtree_idx = chain->subtree_slot_idx;
        andes::global_free(chain);

        gp_view->slots()[gp_subtree_idx] =
            ReducerType::combine(gp_view->slots()[gp_subtree_idx], acc);
        // Flag the grandparent: its fold needs to iterate subtree slots now.
        atomicOr(&gp_view->has_subtree, 1u);
        __threadfence();
        uint32_t prev = atomicSub(&gp_view->pending, 1u);
        if (prev != 1u) return;

        fold_view_or_spawn(gp_view, meta, task_path_ptr, executor, init_args,
                            guaranteed_first, round,
                            reducer_ptr, future_ptr, carry_ptr, parent_reducer_ptr,
                            is_first);
    }

    /// Inline-fold-or-spawn entry point.
    ///
    /// `view` is assumed fully settled (its `pending` has drained to 0). One
    /// of two paths:
    ///   - `view->slot_count() <= INLINE_FOLD_THRESHOLD`: fold the slots
    ///     sequentially in slot-index order (matches the JoinTask tile
    ///     reduction's left-leaning parenthesization), free the view, then
    ///     cascade up the parent chain. The cascade keeps walking until it
    ///     hits a parent whose `atomicSub` returned >1 (someone else still
    ///     writing), or a too-big view (spawn a JoinTask there), or the root
    ///     (commit the accumulator + spawn EXTRACT_REDUCER_RESULT).
    ///   - Otherwise: allocate a JoinTask + partials buffer and submit.
    ///
    /// This is the single dispatch point for "fold this settled view";
    /// `DETERMINISTIC_REDUCE`'s handler and the JoinTask terminal cascade
    /// both go through it. Walking the cascade inline replaces O(N)
    /// JoinTask launches with a single thread's combine loop — the dominant
    /// speed-up for tree-recurse pipelines.
    static __device__ void fold_view_or_spawn(
        DetView<value_type>* view,
        DeterministicReducerMetadata<ReducerType>* meta,
        CleanTaskPathType* task_path_ptr,
        ExecutorType* executor,
        CurrentArgsPack init_args,
        bool guaranteed_first,
        uint32_t round,
        ReducerMetadataBase* reducer_ptr, void* future_ptr, void* carry_ptr,
        ReducerMetadataBase* parent_reducer_ptr, bool is_first)
    {
        while (view != nullptr) {
            // Skip identity-only subtree slots when:
            //   - slots_per_child == 2 (subtree slots exist at all), AND
            //   - no chain merge ever fired (has_subtree == 0).
            // For slots_per_child == 1 every slot is a body slot and we fold
            // straight through; for slots_per_child == 2 with has_subtree set
            // we must read every slot.
            const bool skip_subtree = (view->slots_per_child == 2u)
                                      && (view->has_subtree == 0u);
            const uint64_t effective_n = skip_subtree ? view->fanout : view->slot_count();

            // Big view → parallel JoinTask path
            if (effective_n > INLINE_FOLD_THRESHOLD) {
                uint64_t in_n  = effective_n;
                uint64_t out_n = (in_n + TILE - 1) / TILE;

                void* partials_mem = andes::global_malloc(out_n * sizeof(value_type));
                andes_assert(partials_mem != nullptr,
                             "DeterministicJoinTask::fold_view_or_spawn: partials alloc failed\n");
                auto* partials = static_cast<value_type*>(partials_mem);

                void* task_mem = andes::global_malloc(sizeof(DeterministicJoinTask));
                andes_assert(task_mem != nullptr,
                             "DeterministicJoinTask::fold_view_or_spawn: JoinTask alloc failed\n");
                auto* next_task = new (task_mem) DeterministicJoinTask(
                    view,
                    /*slots_in*/             view->slots(),
                    /*slots_out*/            partials,
                    /*n_in*/                 in_n,
                    /*n_out*/                out_n,
                    /*in_is_view_storage*/   true,
                    /*body_only*/            skip_subtree,
                    meta, task_path_ptr, executor, init_args, guaranteed_first);

                next_task->reducer_ptr        = reducer_ptr;
                next_task->future_ptr         = future_ptr;
                next_task->carry_ptr          = carry_ptr;
                next_task->parent_reducer_ptr = parent_reducer_ptr;
                next_task->is_first           = is_first;
                next_task->n_threads_in_task  = static_cast<uint32_t>(out_n);

                __threadfence();
                executor->submit(next_task, round);
                return;
            }

            // Small view → sequential inline fold (slot-index ordered).
            // Stride is 2 only when we're skipping identity subtree slots in a
            // SLOTS_PER_CHILD == 2 view; otherwise the slot array is dense.
            value_type fold = ReducerType::default_value();
            value_type* slots = view->slots();
            const uint64_t stride = skip_subtree ? SLOTS_PER_CHILD : 1u;
            for (uint64_t i = 0; i < effective_n; ++i) {
                fold = ReducerType::combine(fold, slots[i * stride]);
            }

            // Capture parent metadata before freeing the view
            DetView<value_type>* parent        = view->parent;
            SubtreeChain<value_type>* parent_chain = view->parent_chain;
            value_type* parent_slot            = view->parent_slot;
            uint32_t* parent_pending           = view->parent_pending;
            andes::global_free(view);

            // Root: commit fold to accumulator and queue EXTRACT_REDUCER_RESULT
            if (parent_slot == nullptr) {
                meta->reducer.accumulator = fold;
                __threadfence();
                auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                    init_args, reducer_ptr, future_ptr, carry_ptr, parent_reducer_ptr, guaranteed_first);
                andes_assert(next_task != nullptr,
                             "DeterministicJoinTask::fold_view_or_spawn: EXTRACT continuation alloc failed\n");
                next_task->det_view_array    = nullptr;
                next_task->det_view_slot_idx = 0;
                next_task->det_subtask_count = 0;
                next_task->det_subtask_chain = nullptr;
                executor->defer(next_task);
                return;
            }

            // Non-root: combine fold into parent slot, then decrement parent's pending.
            //
            // When parent_chain is null, parent_slot lives inside parent's slot
            // array (always a subtree slot — sub-DetView spawn sites never
            // write to a body slot of their parent). Flag the parent so its
            // eventual fold iterates subtree slots. When parent_chain is non-
            // null, parent_slot lives in a chain; drain_chain_then_cascade ORs
            // the flag on the chain's grandparent when it writes there.
            *parent_slot = ReducerType::combine(*parent_slot, fold);
            if (parent_chain == nullptr) {
                atomicOr(&parent->has_subtree, 1u);
            }
            __threadfence();
            andes_assert(parent_pending != nullptr,
                         "DeterministicJoinTask::fold_view_or_spawn: non-root view has null parent_pending\n");
            uint32_t prev = atomicSub(parent_pending, 1u);
            if (prev != 1u) return;  // not last writer on parent

            // I'm last on parent. Continue the cascade ITERATIVELY — do NOT
            // recurse here. The cascade walks one level per tree depth, so a
            // recursive fold<->drain call overflows the device stack on deep
            // trees (default ~1KB/thread in Release builds), which faulted with
            // an illegal memory access on deep recurse trees (see TreeTidSum).
            if (parent_chain != nullptr) {
                // parent_pending pointed into a SubtreeChain. Drain it inline
                // (single-thread fold of its chunked slots in insertion order),
                // write into the grandparent's subtree slot, free the chain, and
                // continue the cascade from the grandparent iff we're its last
                // writer. This is drain_chain_then_cascade's body inlined so the
                // cascade costs O(1) stack; that helper remains for the JoinTask
                // terminal path, where it then calls this (now iterative) fold once.
                value_type acc = parent_chain->identity;
                uint32_t total = parent_chain->count;
                SubtreeChunk<value_type>* cur = parent_chain->head;
                uint32_t ci = 0;
                while (cur != nullptr && ci < total) {
                    uint32_t in_chunk = total - ci;
                    if (in_chunk > SubtreeChunk<value_type>::CAPACITY) {
                        in_chunk = SubtreeChunk<value_type>::CAPACITY;
                    }
                    for (uint32_t k = 0; k < in_chunk; ++k) {
                        acc = ReducerType::combine(acc, cur->slots[k]);
                    }
                    ci += in_chunk;
                    auto* next_chunk = cur->next;
                    andes::global_free(cur);
                    cur = next_chunk;
                }
                DetView<value_type>* gp_view = parent_chain->parent_view;
                uint64_t gp_subtree_idx      = parent_chain->subtree_slot_idx;
                andes::global_free(parent_chain);

                gp_view->slots()[gp_subtree_idx] =
                    ReducerType::combine(gp_view->slots()[gp_subtree_idx], acc);
                atomicOr(&gp_view->has_subtree, 1u);
                __threadfence();
                uint32_t gp_prev = atomicSub(&gp_view->pending, 1u);
                if (gp_prev != 1u) return;   // not last writer on grandparent
                view = gp_view;              // last writer — fold grandparent next iteration
                continue;
            }
            // parent_pending pointed into a DetView — loop and fold it next.
            view = parent;
        }
    }

    __device__ void inherit_det_view(GpuTaskBase* t) {
        // After the root fold, the EXTRACT_REDUCER_RESULT continuation
        // doesn't write any further slots — clear det_view to be hygienic.
        t->det_view_array   = nullptr;
        t->det_view_slot_idx = 0;
        t->det_subtask_count = 0;
    }

    __device__ void destroy() override {}

    __device__ bool ready() const override { return true; }

    __device__ uint64_t get_total_threads() const override {
        return n_out * TILE;
    }
};

}  // namespace andes

#endif  // ANDES_DET_REDUCE_JOIN_CUH
