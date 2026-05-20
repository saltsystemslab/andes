/**
 * @file det_aggregate_join.cuh
 * @brief Cascade primitives for `deterministic_aggregate` Phase 3.
 *
 * When a DetAggregateView's pending drains to 0 (every body slot written
 * and every chain merge settled), the cascade walks the view's slots,
 * concatenates each LeafContrib into a fresh global buffer, and writes
 * the resulting LeafContrib into the parent — either a parent
 * DetAggregateView's subtree slot, or an AggregateSubtreeChain chunk slot
 * (when this view was spawned by ctx.subtask). At the root (parent ==
 * nullptr and parent_chain == nullptr) the concatenated buffer is copied
 * into the result ConcurrentVector and EXTRACT_AGGREGATE_RESULT is queued.
 *
 * Dispatch (Phase 3e):
 *   - For small per-level concat work (< AGG_INLINE_CONCAT_THRESHOLD
 *     elements) the cascade runs inline in the last-writer thread — same
 *     as Phase 3a–3d.
 *   - For larger work, `aggregate_cascade_finalize` spawns an
 *     `AggregateConcatTask` that runs one block of TILE=256 threads in
 *     parallel: thread 0 sums slot counts and allocates the output
 *     buffer; all threads copy their slot ranges cooperatively; thread 0
 *     of the block then writes the parent slot, atomicSubs parent
 *     pending, and (if the parent is now drained) recursively invokes
 *     `aggregate_cascade_finalize` on the parent — which may itself
 *     decide inline or spawn at that level.
 *
 * The parallel path mirrors `det_reduce_join.cuh`'s
 * `fold_view_or_spawn`. Per-slot per-thread strided copy is used (each
 * thread processes slot indices in stride-TILE pattern). For typical
 * usage with roughly uniform slot sizes this is well balanced.
 */

#ifndef ANDES_DET_AGGREGATE_JOIN_CUH
#define ANDES_DET_AGGREGATE_JOIN_CUH

#include <andes/core/det_aggregate_view.cuh>
#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
#include <andes/operations/reduce.cuh>   // DeterministicAggregateMetadata<T>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <cstdint>

namespace andes {

/// Concatenate one DetAggregateView's body+subtree slots (each of type
/// LeafContrib<E>) into a single freshly allocated buffer. Returns the
/// merged LeafContrib; the per-slot `data` buffers are freed as we go.
/// `out_buf` is nullptr when `out_count == 0`.
///
/// Spins past sentinel (~0u) values in slot.count — these mark "writer
/// has not yet committed visibly" under the Phase 3e race investigation
/// (Step 2 in docs/issues/phase3e-cascade-race-diagnosis-plan.md).
template<typename E>
__device__ inline LeafContrib<E> aggregate_view_concat(
    DetAggregateView<LeafContrib<E>>* view)
{
    using SlotT = LeafContrib<E>;
    SlotT* slots = view->slots();
    const uint64_t n_slots = view->slot_count();
    constexpr uint64_t SENTINEL = ~uint64_t{0};

    // Helper: load slot count, spinning past sentinel up to a budget.
    auto load_count = [&](uint64_t idx) -> uint64_t {
        uint64_t c = slots[idx].count;
        int spins = 0;
        while (c == SENTINEL && spins < 4096) {
            __nanosleep(100);
            __threadfence();
            c = slots[idx].count;
            ++spins;
        }
        return (c == SENTINEL) ? 0 : c;
    };

    // First pass: total count.
    uint64_t total = 0;
    for (uint64_t i = 0; i < n_slots; ++i) total += load_count(i);

    if (total == 0) {
        // Free per-slot buffers (defensive — should all be nullptr).
        for (uint64_t i = 0; i < n_slots; ++i) {
            if (slots[i].data != nullptr) andes::global_free(slots[i].data);
        }
        return LeafContrib<E>{nullptr, 0};
    }

    void* buf_mem = andes::global_malloc(total * sizeof(E));
    andes_assert(buf_mem != nullptr,
                 "aggregate_view_concat: result buffer alloc failed (total=", total, ")\n");
    E* buf = static_cast<E*>(buf_mem);

    // Second pass: copy slot contributions in spawn order, free per-slot.
    // Use the same load_count helper so we don't reread a stale sentinel.
    uint64_t off = 0;
    for (uint64_t i = 0; i < n_slots; ++i) {
        SlotT& s = slots[i];
        const uint64_t c = load_count(i);
        for (uint64_t j = 0; j < c; ++j) {
            buf[off + j] = s.data[j];
        }
        off += c;
        if (s.data != nullptr) andes::global_free(s.data);
    }
    return LeafContrib<E>{buf, total};
}

/// Concatenate one AggregateSubtreeChain's chunk slots (each holding a
/// LeafContrib<E> from a sub-view cascade) into a single fresh buffer.
/// Chunks and their per-slot `data` buffers are freed as we go.
///
/// Spins past sentinel (~0u) values in chunk slot.count to handle the
/// same memory-visibility race as `aggregate_view_concat` (Step 2 of the
/// Phase 3e race diagnostic plan).
template<typename E>
__device__ inline LeafContrib<E> aggregate_chain_concat(
    AggregateSubtreeChain<E>* chain)
{
    constexpr uint64_t SENTINEL = ~uint64_t{0};
    auto load_chunk_count = [](LeafContrib<E>& slot) -> uint64_t {
        uint64_t c = slot.count;
        int spins = 0;
        while (c == SENTINEL && spins < 4096) {
            __nanosleep(100);
            __threadfence();
            c = slot.count;
            ++spins;
        }
        return (c == SENTINEL) ? 0 : c;
    };
    // First pass: total count.
    uint64_t total = 0;
    {
        AggregateSubtreeChunk<E>* cur = chain->head;
        uint32_t i = 0;
        const uint32_t n = chain->count;
        while (cur != nullptr && i < n) {
            uint32_t in_chunk = n - i;
            if (in_chunk > AggregateSubtreeChunk<E>::CAPACITY) {
                in_chunk = AggregateSubtreeChunk<E>::CAPACITY;
            }
            for (uint32_t k = 0; k < in_chunk; ++k) {
                total += load_chunk_count(cur->slots[k]);
            }
            i += in_chunk;
            cur = cur->next;
        }
    }

    if (total == 0) {
        // Walk and free chunks + any (empty) per-slot data.
        AggregateSubtreeChunk<E>* cur = chain->head;
        while (cur != nullptr) {
            for (uint32_t k = 0; k < AggregateSubtreeChunk<E>::CAPACITY; ++k) {
                if (cur->slots[k].data != nullptr) andes::global_free(cur->slots[k].data);
            }
            auto* next = cur->next;
            andes::global_free(cur);
            cur = next;
        }
        return LeafContrib<E>{nullptr, 0};
    }

    void* buf_mem = andes::global_malloc(total * sizeof(E));
    andes_assert(buf_mem != nullptr,
                 "aggregate_chain_concat: result buffer alloc failed (total=", total, ")\n");
    E* buf = static_cast<E*>(buf_mem);

    // Second pass: copy + free chunks.
    uint64_t off = 0;
    {
        AggregateSubtreeChunk<E>* cur = chain->head;
        uint32_t i = 0;
        const uint32_t n = chain->count;
        while (cur != nullptr && i < n) {
            uint32_t in_chunk = n - i;
            if (in_chunk > AggregateSubtreeChunk<E>::CAPACITY) {
                in_chunk = AggregateSubtreeChunk<E>::CAPACITY;
            }
            for (uint32_t k = 0; k < in_chunk; ++k) {
                auto& s = cur->slots[k];
                const uint64_t c = load_chunk_count(s);
                for (uint64_t j = 0; j < c; ++j) buf[off + j] = s.data[j];
                off += c;
                if (s.data != nullptr) andes::global_free(s.data);
            }
            i += in_chunk;
            auto* next = cur->next;
            andes::global_free(cur);
            cur = next;
        }
    }
    return LeafContrib<E>{buf, total};
}

/// Threshold (in elements) below which the cascade concat at one level runs
/// inline in the last-writer thread, above which it spawns a parallel
/// AggregateConcatTask.
///
/// Currently pinned to UINT64_MAX (spawn disabled). The spawned-task path
/// has an unresolved Release-mode race at high scale (N≥1024 × D≥10): some
/// FOR_EACH-child body slots are intermittently observed as count==0 by
/// the cascade reader even though the producer wrote {buf,1} and fenced
/// before its atomicSub on view->pending. Iterated diagnosis (consumer
/// __threadfence, __threadfence_system, volatile reads, atomic reads,
/// sentinel-init + spin) narrowed the failure threshold but did not close
/// it. Until we redesign with Option D (single-block cooperative root
/// concat, no kernel boundary) or one of the alternatives, force inline.
/// See docs/issues/phase3e-cascade-race-diagnosis-plan.md.
inline constexpr uint64_t AGG_INLINE_CONCAT_THRESHOLD = ~uint64_t{0};

// Forward declaration: defined below.
template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct AggregateConcatTask;

/// Cascade entry point. Called by:
///   - the DET_AGGREGATE handler when a view's pending just drained, and
///   - AggregateConcatTask's epilogue when the parallel concat at one
///     level finished and its parent just drained.
///
/// Walks the cascade UP from `view`, deciding at each level whether to
/// concat inline (small total) or spawn a parallel task (large total).
/// When the root is reached the result ConcurrentVector is allocated, the
/// concatenated data is copied into it, and EXTRACT_AGGREGATE_RESULT is
/// queued via `task_path_ptr->createNextTask<ContinuationIndex, InitialArgsTuple>`.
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
    bool                                     is_first,
    bool                                     guaranteed_first,
    uint32_t                                 round)
{
    using SlotT = LeafContrib<E>;
    DetAggregateView<SlotT>* cur_view = view;

    while (true) {
        // Consumer-side fence: cur_view's pending atomicSub just returned
        // prev==1 above (in the caller, or from the previous loop iter
        // below). CUDA atomics are RELAXED w.r.t. other memory accesses,
        // so without this fence our subsequent slot reads can return
        // stale cached values for writes the other producers committed
        // before their own atomicSub. Mirrors the producer's
        // __threadfence() pattern. Without this fence, LargeRoot-style
        // workloads (N=1024 fanout × deep cascade) lose ~2-10% of slot
        // contributions non-deterministically.
        __threadfence();

        SlotT* slots = cur_view->slots();
        const uint64_t n_slots = cur_view->slot_count();

        // Compute total_count by walking slots once. Cheap (O(n_slots)).
        // Step 2 of the Phase 3e race diagnosis: body slots are
        // sentinel-init'd to ~0u; if we read UINT64_MAX, the producer
        // hasn't committed visibly yet — spin with a bounded budget.
        uint64_t total = 0;
        constexpr uint64_t SENTINEL = ~uint64_t{0};
        constexpr int kMaxSpin = 4096;
        for (uint64_t i = 0; i < n_slots; ++i) {
            uint64_t c = slots[i].count;
            int spins = 0;
            while (c == SENTINEL && spins < kMaxSpin) {
                __nanosleep(100);
                __threadfence();
                c = slots[i].count;
                ++spins;
            }
            // If still sentinel after the spin budget, treat as missing
            // (count==0). This shouldn't happen if the producer/consumer
            // synchronisation is correct.
            if (c == SENTINEL) c = 0;
            total += c;
        }

        // Spawn parallel task if work is large enough to amortise launch.
        if (total >= AGG_INLINE_CONCAT_THRESHOLD) {
            using TaskT = AggregateConcatTask<E, TaskPathType, ContinuationIndex,
                                              InitialArgsTuple, CurrentArgsPack, ExecutorType>;
            void* mem = andes::global_malloc(sizeof(TaskT));
            andes_assert(mem != nullptr, "aggregate_cascade_finalize: AggregateConcatTask alloc failed\n");
            auto* task = new (mem) TaskT(
                cur_view, meta, task_path_ptr, executor, init_args, guaranteed_first, total);
            task->reducer_ptr        = reducer_ptr;
            task->future_ptr         = future_ptr;
            task->carry_ptr          = carry_ptr;
            task->parent_reducer_ptr = parent_reducer_ptr;
            // is_first / round propagate via executor->submit.
            __threadfence();
            executor->submit(task, round);
            return;
        }

        // Inline concat (small total). Re-spin past sentinel in the copy
        // loop too — body slots that were pre-claimed (atomicSub) but never
        // written (e.g. an outer FOR_EACH whose spawning thread has no body
        // value) keep count==SENTINEL after the count-pass spin times out
        // and falls through to 0. Reading raw s.count here would loop
        // ~18-quintillion times against a nullptr s.data.
        auto slot_count = [&](uint64_t idx) -> uint64_t {
            uint64_t c = slots[idx].count;
            int spins = 0;
            while (c == SENTINEL && spins < kMaxSpin) {
                __nanosleep(100);
                __threadfence();
                c = slots[idx].count;
                ++spins;
            }
            return (c == SENTINEL) ? 0 : c;
        };
        SlotT contrib;
        if (total == 0) {
            for (uint64_t i = 0; i < n_slots; ++i) {
                if (slots[i].data != nullptr) andes::global_free(slots[i].data);
            }
            contrib = SlotT{nullptr, 0};
        } else {
            void* buf_mem = andes::global_malloc(total * sizeof(E));
            andes_assert(buf_mem != nullptr,
                         "aggregate_cascade_finalize: result buffer alloc failed (total=", total, ")\n");
            E* buf = static_cast<E*>(buf_mem);
            uint64_t off = 0;
            for (uint64_t i = 0; i < n_slots; ++i) {
                const SlotT& s = slots[i];
                const uint64_t c = slot_count(i);
                for (uint64_t j = 0; j < c; ++j) buf[off + j] = s.data[j];
                off += c;
                if (s.data != nullptr) andes::global_free(s.data);
            }
            contrib = SlotT{buf, total};
        }

        // Cascade up: write parent slot, atomicSub parent_pending, etc.
        auto* parent_view    = cur_view->parent;
        auto* parent_chain_v = static_cast<AggregateSubtreeChain<E>*>(cur_view->parent_chain);
        auto* parent_slot    = cur_view->parent_slot;
        auto* parent_pending = cur_view->parent_pending;
        andes::global_free(cur_view);

        if (parent_chain_v != nullptr) {
            *parent_slot = contrib;
            __threadfence();
            uint32_t prev = atomicSub(&parent_chain_v->pending, 1u);
            if (prev != 1u) return;  // someone else will drive cascade from here
            // Chain drained — fence so the chunk-slot writes from other
            // ctx.subtask cascades (each fenced before their atomicSub
            // above) are visible to our read in aggregate_chain_concat.
            __threadfence();
            auto* gp_view = parent_chain_v->parent_view;
            uint64_t gp_subtree_idx = parent_chain_v->subtree_slot_idx;
            SlotT chain_contrib = aggregate_chain_concat<E>(parent_chain_v);
            andes::global_free(parent_chain_v);
            gp_view->slots()[gp_subtree_idx] = chain_contrib;
            atomicOr(&gp_view->has_subtree, 1u);
            __threadfence();
            uint32_t gp_prev = atomicSub(&gp_view->pending, 1u);
            if (gp_prev != 1u) return;
            cur_view = gp_view;
        } else if (parent_view != nullptr) {
            *parent_slot = contrib;
            __threadfence();
            uint32_t prev = atomicSub(parent_pending, 1u);
            if (prev != 1u) return;
            cur_view = parent_view;
        } else {
            // ROOT — produce result ConcurrentVector. Use bulk_init from the
            // already-concatenated contrib buffer (one big memcpy via
            // directory backings, no per-element atomicAdd on size_).
            void* vec_mem = andes::global_malloc(sizeof(ConcurrentVector<E>));
            andes_assert(vec_mem != nullptr,
                         "aggregate_cascade_finalize: ConcurrentVector alloc failed\n");
            auto* vec = new (vec_mem) ConcurrentVector<E>();
            vec->init();
            if (contrib.count > 0) {
                vec->bulk_init(contrib.data, contrib.count);
            }
            if (contrib.data != nullptr) andes::global_free(contrib.data);
            meta->vector = vec;
            __threadfence();

            auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                make_arg_pack(vec),
                reducer_ptr,
                future_ptr,
                carry_ptr,
                parent_reducer_ptr,
                guaranteed_first);
            andes_assert(next_task != nullptr,
                         "aggregate_cascade_finalize: failed to allocate EXTRACT_AGGREGATE_RESULT continuation\n");
            next_task->det_view_array     = nullptr;
            next_task->det_view_slot_idx  = 0;
            next_task->det_subtask_count  = 0;
            next_task->det_subtask_chain  = nullptr;
            next_task->det_aggregate_view = nullptr;
            executor->defer(next_task);
            return;
        }
    }
}

/// Single-block multi-threaded task that concatenates one DetAggregateView's
/// slot array in parallel. Spawned by `aggregate_cascade_finalize` when the
/// level's total element count is large enough to amortise the CDP launch.
///
/// Run() lifecycle (single block of TILE threads):
///   - Thread 0: walk slots, allocate the output buffer.
///   - All threads: copy slots in stride-TILE pattern (each thread takes
///     slot indices t, t+TILE, t+2*TILE, ...). Each slot's `data` buffer
///     is freed by its assigned thread after the copy.
///   - Thread 0 epilogue: free the view, write parent slot or chain slot,
///     atomicSub the parent's pending, and (if drained) call
///     `aggregate_cascade_finalize` on the parent — which may itself
///     decide inline or spawn at the next level.
template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct AggregateConcatTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;
    static constexpr uint32_t TILE = 256;

    DetAggregateView<LeafContrib<E>>*   view;
    DeterministicAggregateMetadata<E>*  meta;
    CleanTaskPathType*                  task_path_ptr;
    ExecutorType*                       executor;
    CurrentArgsPack                     init_args;
    bool                                guaranteed_first;
    uint64_t                            total_count;   ///< set by spawner; total elements in this view
    E*                                  out_buf;       ///< set by thread 0 in run() phase 0

    __device__ AggregateConcatTask(
        DetAggregateView<LeafContrib<E>>* v,
        DeterministicAggregateMetadata<E>* m,
        CleanTaskPathType* tp,
        ExecutorType* exec,
        CurrentArgsPack args,
        bool gf,
        uint64_t total)
        : GpuTaskBase(TILE, TILE),
          view(v), meta(m),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf),
          total_count(total), out_buf(nullptr)
    {
        run_direct = &AggregateConcatTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggregateConcatTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*allocator*/, uint32_t round,
                        uint64_t logical_tid, uint32_t block_id) override {
        // Single-block task: n_threads_in_task == TILE, block_size == TILE.
        // The within-block thread index is `block_id` (see map_to_block_id below).
        const uint32_t t = block_id;

        // Consumer-side fence: the cascade thread that spawned us did
        // atomicSub returning prev==1 on view->pending, so all producer-
        // side writes to view->slots() were committed before that atomic.
        // CUDA atomics are relaxed w.r.t. other memory accesses, and the
        // CDP fire-and-forget launch crossing into this kernel can leave
        // stale L1/L2 caches. __threadfence_system is the strictest scope
        // (host+device); device-scope __threadfence was insufficient at
        // N=1024 × deep cascade.
        __threadfence_system();

        LeafContrib<E>* slots = view->slots();
        const uint64_t n_slots = view->slot_count();

        // Phase 0: thread 0 allocates output buffer (total_count was set by spawner).
        if (t == 0) {
            if (total_count > 0) {
                void* mem = andes::global_malloc(total_count * sizeof(E));
                andes_assert(mem != nullptr,
                             "AggregateConcatTask: out_buf alloc failed (total=", total_count, ")\n");
                out_buf = static_cast<E*>(mem);
            } else {
                out_buf = nullptr;
            }
        }
        __syncthreads();

        // Phase 1: each thread copies its assigned slots (stride-TILE pattern).
        // To compute its destination offset, each thread scans prior slots'
        // counts cumulatively as it walks its strided range. The strided
        // pattern means thread t handles slots t, t+TILE, t+2*TILE, ...
        // We can't use a single global prefix-sum array without another
        // allocation; per-thread cumulative scan over O(n_slots) divided by
        // TILE work is fine since n_slots is bounded by 2 * fanout.
        if (out_buf != nullptr) {
            // Step 2 spin-past-sentinel: body slots are sentinel-init'd
            // to ~0u; a stale read returns the sentinel, not 0.
            constexpr uint64_t SENTINEL = ~uint64_t{0};
            auto load_count = [&](uint64_t idx) -> uint64_t {
                uint64_t c = slots[idx].count;
                int spins = 0;
                while (c == SENTINEL && spins < 4096) {
                    __nanosleep(100);
                    __threadfence();
                    c = slots[idx].count;
                    ++spins;
                }
                return (c == SENTINEL) ? 0 : c;
            };
            // Precompute offset[t]: sum of counts for slots [0..t).
            uint64_t off = 0;
            for (uint64_t i = 0; i < t && i < n_slots; ++i) off += load_count(i);
            // Walk strided slots.
            for (uint64_t i = t; i < n_slots; i += TILE) {
                LeafContrib<E>& s = slots[i];
                const uint64_t c = load_count(i);
                for (uint64_t j = 0; j < c; ++j) {
                    out_buf[off + j] = s.data[j];
                }
                off += c;
                if (s.data != nullptr) andes::global_free(s.data);
                // Skip forward by the counts of slots between i and i+TILE.
                for (uint64_t k = i + 1; k < i + TILE && k < n_slots; ++k) {
                    off += load_count(k);
                }
            }
        }
        __syncthreads();

        // Phase 2: thread 0 frees view, cascades up.
        if (t == 0) {
            LeafContrib<E> contrib{out_buf, total_count};

            auto* parent_view    = view->parent;
            auto* parent_chain_v = static_cast<AggregateSubtreeChain<E>*>(view->parent_chain);
            auto* parent_slot    = view->parent_slot;
            auto* parent_pending = view->parent_pending;
            andes::global_free(view);

            if (parent_chain_v != nullptr) {
                *parent_slot = contrib;
                __threadfence();
                uint32_t prev = atomicSub(&parent_chain_v->pending, 1u);
                if (prev == 1u) {
                    // Chain drained — drain into grandparent subtree slot,
                    // then continue cascade from there.
                    auto* gp_view = parent_chain_v->parent_view;
                    uint64_t gp_subtree_idx = parent_chain_v->subtree_slot_idx;
                    LeafContrib<E> chain_contrib = aggregate_chain_concat<E>(parent_chain_v);
                    andes::global_free(parent_chain_v);
                    gp_view->slots()[gp_subtree_idx] = chain_contrib;
                    atomicOr(&gp_view->has_subtree, 1u);
                    __threadfence();
                    uint32_t gp_prev = atomicSub(&gp_view->pending, 1u);
                    if (gp_prev == 1u) {
                        aggregate_cascade_finalize<E, TaskPathType, ContinuationIndex,
                                                   InitialArgsTuple, CurrentArgsPack, ExecutorType>(
                            gp_view, meta, task_path_ptr, executor, init_args,
                            this->reducer_ptr, this->future_ptr, this->carry_ptr,
                            this->parent_reducer_ptr, /*is_first=*/false, guaranteed_first, round);
                    }
                }
            } else if (parent_view != nullptr) {
                *parent_slot = contrib;
                __threadfence();
                uint32_t prev = atomicSub(parent_pending, 1u);
                if (prev == 1u) {
                    aggregate_cascade_finalize<E, TaskPathType, ContinuationIndex,
                                               InitialArgsTuple, CurrentArgsPack, ExecutorType>(
                        parent_view, meta, task_path_ptr, executor, init_args,
                        this->reducer_ptr, this->future_ptr, this->carry_ptr,
                        this->parent_reducer_ptr, /*is_first=*/false, guaranteed_first, round);
                }
            } else {
                // ROOT — produce result CV via bulk_init (no per-element atomics).
                void* vec_mem = andes::global_malloc(sizeof(ConcurrentVector<E>));
                andes_assert(vec_mem != nullptr,
                             "AggregateConcatTask: ConcurrentVector alloc failed\n");
                auto* vec = new (vec_mem) ConcurrentVector<E>();
                vec->init();
                if (contrib.count > 0) {
                    vec->bulk_init(contrib.data, contrib.count);
                }
                if (contrib.data != nullptr) andes::global_free(contrib.data);
                meta->vector = vec;
                __threadfence();

                auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                    make_arg_pack(vec),
                    this->reducer_ptr,
                    this->future_ptr,
                    this->carry_ptr,
                    this->parent_reducer_ptr,
                    guaranteed_first);
                andes_assert(next_task != nullptr,
                             "AggregateConcatTask: failed to allocate EXTRACT_AGGREGATE_RESULT continuation\n");
                next_task->det_view_array     = nullptr;
                next_task->det_view_slot_idx  = 0;
                next_task->det_subtask_count  = 0;
                next_task->det_subtask_chain  = nullptr;
                next_task->det_aggregate_view = nullptr;
                executor->defer(next_task);
            }
        }
        return true;
    }

    __device__ uint64_t get_total_threads() const override { return TILE; }

    // Single-block task: tid 0..TILE-1 maps to a single logical slot with
    // block_id == within-block thread index. Mirrors DeterministicJoinTask's
    // mapping for cooperative single-block work.
    __device__ uint64_t map_to_logical_tid(uint64_t /*internal_tid*/) const override { return 0; }
    __device__ uint64_t map_to_block_id(uint64_t internal_tid) const override { return internal_tid; }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_JOIN_CUH
