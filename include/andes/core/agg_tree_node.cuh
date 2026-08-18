// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file agg_tree_node.cuh
 * @brief Lock-free depth-D tree primitive for deterministic_aggregate
 *        (static-fanout for_each chains, no recurse).
 *
 * ── What this is ────────────────────────────────────────────────────
 *
 * AggTreeNode generalizes Phase 1's flat-billion lock-free finalize to
 * arbitrary depth-D nested for_each. When every fanout in the chain is
 * known at spawn time (i.e. no RECURSE between outer FOR_EACH and the
 * DETERMINISTIC_AGGREGATE), the tree's shape is fully determined by the
 * time the root task spawns, so each leaf can compute its absolute
 * output index from its hierarchical coordinates and write directly into
 * a contiguous flat buffer. No atomic cascade, no per-level materialize
 * task — just round ordering as the implicit barrier.
 *
 * ── Why a flat buffer instead of nested AggNode/AggSlot ─────────────
 *
 * Phase 3 (agg_phase3.cuh) builds an explicit tree of AggNode + AggSlot
 * because its shape is *dynamic* — RECURSE / WHILE_LOOP / SUBFLOW can
 * spawn arbitrary sub-trees, and the cascade has to atomic-tag slots up
 * to the root before the level-by-level materialize can run.
 *
 * For the static-fanout case AggTreeNode targets, the tree shape is
 * completely determined by `fanouts[0..D-1]`. The total leaf count is
 * `N = prod(fanouts)`. A leaf at hierarchical position
 * `(i_0, i_1, ..., i_{D-1})` is just one element of a flat E[N] buffer
 * at offset
 *
 *     offset = i_0 * strides[0] + i_1 * strides[1] + ... + i_{D-1} * strides[D-1]
 *
 * where `strides[k] = prod(fanouts[k+1..D-1])` (with strides[D-1] = 1).
 *
 * That offset map is what produces deterministic order: walking the
 * output in linear `[0, N)` order is exactly the in-order DFS of the
 * spawn tree, which is the determinism contract `deterministic_aggregate`
 * promises. The flat buffer needs no intermediate AggNode allocations.
 *
 * ── Degenerate cases ────────────────────────────────────────────────
 *
 *   D = 1  : strides = {1}. offset = i_0. Identical to Phase 1's
 *            view->slots()[task_id] zero-copy finalize.
 *   D = 2  : strides = {F_1, 1}. offset = i_0 * F_1 + i_1.
 *   D = 3+ : strides = {F_1*F_2*...*F_{D-1}, ..., F_{D-1}, 1}.
 *
 * The D=1 path is the existing Phase1FlatFinalizeTask behaviour.
 * AggTreeNode is meant to subsume it once the multi-level plumbing is
 * proven (Layer 5), but the depth-1 behaviour is the regression baseline.
 *
 * ── Lifetime ────────────────────────────────────────────────────────
 *
 * Allocated by the outermost FOR_EACH spawn site (once it knows all
 * fanouts — either compile-time-static, or after the dims functor runs
 * at that level). The descriptor (this struct) and the data buffer live
 * until the user's continuation transform consumes the result. They're
 * released via `executor->defer_free(..., 1)` from the finalize task
 * (same pattern as Phase 1's view+vec — see [[defer-free-multi-round]]).
 *
 * ── Determinism contract ────────────────────────────────────────────
 *
 * For two runs with identical inputs and identical fanouts, every leaf
 * writes the same offset because the (i_0, ..., i_{D-1}) hierarchy is a
 * pure function of the spawn structure. Bit-identical output buffer
 * across runs, by construction.
 *
 * ── Templating ──────────────────────────────────────────────────────
 *
 * `D` is a compile-time depth. `fanouts[]` is runtime (since some levels
 * may have dynamic DIMS<>). For chains where ALL fanouts are compile-time
 * constants (Layer 4 detects this), an alternative specialisation could
 * inline strides into the type — TBD if profiling shows the dynamic
 * stride loads are a cost. First cut: dynamic strides for everything,
 * keeps the data path simple.
 */

#ifndef ANDES_AGG_TREE_NODE_CUH
#define ANDES_AGG_TREE_NODE_CUH

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cstdint>

namespace andes {

/**
 * @brief Tagged-pointer helpers so the existing `det_aggregate_view`
 *        field can carry either kind of aggregate root without growing
 *        the task struct.
 *
 * Gallatin's 16-byte alignment guarantees the low 4 bits of any
 * heap pointer are zero, leaving room for kind tags.
 *
 *   AGG_TAG_NODE (0) — Phase 1/2/3 AggNode<E>* (existing).
 *   AGG_TAG_TREE (1) — Fused-dispatch AggTreeNode<E, D>*.
 *
 * Tag 0 is the default so an unmodified spawn site that writes a raw
 * AggNode pointer continues to be interpreted correctly by the leaf
 * handler (untagged == AggNode).
 */
constexpr uint64_t AGG_VIEW_TAG_MASK = 0xFULL;
constexpr uint64_t AGG_VIEW_TAG_NODE = 0ULL;  // existing AggNode<E>*
constexpr uint64_t AGG_VIEW_TAG_TREE = 1ULL;  // new AggTreeNode<E, D>*

__host__ __device__ inline void* agg_view_tag_tree(void* p) {
    return reinterpret_cast<void*>(
        reinterpret_cast<uint64_t>(p) | AGG_VIEW_TAG_TREE);
}

__host__ __device__ inline bool agg_view_is_tree(void* tagged) {
    return (reinterpret_cast<uint64_t>(tagged) & AGG_VIEW_TAG_MASK)
           == AGG_VIEW_TAG_TREE;
}

__host__ __device__ inline void* agg_view_untag(void* tagged) {
    return reinterpret_cast<void*>(
        reinterpret_cast<uint64_t>(tagged) & ~AGG_VIEW_TAG_MASK);
}

/**
 * @tparam E  Element type emitted by each leaf.
 * @tparam D  Tree depth (number of nested FOR_EACH levels). D >= 1.
 *
 * Header layout (D=2 example, sizes in bytes on a 64-bit target):
 *   fanouts[2]   16 (8 + 8)
 *   strides[2]   16 (8 + 8)
 *   data         8
 *   total_size   8
 *   ----
 *   48 bytes header. Followed by N elements of type E at &data[0] (which
 *   points into a separately-allocated flat buffer — see allocate()).
 *
 * The descriptor and the data buffer are TWO allocations: descriptor is
 * small and we want to return it from kernels by pointer; data buffer
 * is potentially huge (N * sizeof(E)) and we want to hand it out to the
 * user as DetAggResult::data with zero copies.
 */
template<typename E, uint32_t D>
struct AggTreeNode {
    static_assert(D >= 1u, "AggTreeNode depth must be >= 1");

    uint64_t fanouts[D];   ///< per-level child count. Set by allocate().
    uint64_t strides[D];   ///< precomputed: strides[k] = prod(fanouts[k+1..D-1]); strides[D-1] = 1.
    E*       data;         ///< flat buffer of size total_size, owned by this node.
    uint64_t total_size;   ///< prod(fanouts). Cached for cheap access.

    /**
     * @brief Construct a tree node + its flat data buffer in one call.
     *
     * Both allocations go through global_malloc (gallatin) so they're
     * 16-byte aligned — compatible with defer_free's counter encoding.
     *
     * @param fanouts_in  Per-level fanout array of length D. Must all be > 0.
     * @return Pointer to a fully-initialised AggTreeNode, or nullptr if
     *         either allocation failed.
     */
    static __device__ AggTreeNode<E, D>* allocate(const uint64_t (&fanouts_in)[D]);

    /**
     * @brief Compute the absolute leaf offset into `data[]` for a given
     *        hierarchical leaf coordinate.
     *
     * @param hierarchy  (i_0, i_1, ..., i_{D-1}) where 0 <= i_k < fanouts[k].
     * @return Offset in [0, total_size).
     *
     * Hot path. Pure function of hierarchy + strides; no atomics, no
     * memory writes. Inlined; compiler unrolls the D-element loop when
     * D is small.
     */
    __device__ uint64_t leaf_offset(const uint64_t (&hierarchy)[D]) const;

    /**
     * @brief Slot reference for the given hierarchy. Convenience wrapper
     *        around `data[leaf_offset(hierarchy)]`.
     *
     * Leaf tasks call this once with their (i_0, ..., i_{D-1}) and write
     * their value. No coordination with sibling leaves needed — each leaf
     * has a unique offset by construction.
     */
    __device__ E& leaf_slot(const uint64_t (&hierarchy)[D]);
};


// ── Implementation ─────────────────────────────────────────────────

template<typename E, uint32_t D>
__device__ inline AggTreeNode<E, D>*
AggTreeNode<E, D>::allocate(const uint64_t (&fanouts_in)[D]) {
    // Compute total leaf count and per-level strides.
    // strides[D-1] = 1
    // strides[k]   = strides[k+1] * fanouts[k+1]   for k in [0, D-2]
    // total_size   = strides[0] * fanouts[0]
    uint64_t strides_tmp[D];
    strides_tmp[D - 1u] = 1ULL;
    for (uint32_t k = D - 1u; k != 0u; --k) {
        andes_assert(fanouts_in[k] > 0u,
                     "AggTreeNode::allocate: fanout at level ", k, " is zero\n");
        strides_tmp[k - 1u] = strides_tmp[k] * fanouts_in[k];
    }
    andes_assert(fanouts_in[0] > 0u,
                 "AggTreeNode::allocate: fanout at level 0 is zero\n");
    const uint64_t total = strides_tmp[0] * fanouts_in[0];

    // Two allocations: descriptor + flat data buffer. Both must come
    // from gallatin (16-byte aligned) so they're compatible with
    // defer_free's low-4-bit counter encoding.
    void* desc_mem = andes::global_malloc(sizeof(AggTreeNode<E, D>));
    if (desc_mem == nullptr) return nullptr;
    void* data_mem = andes::global_malloc(total * sizeof(E));
    if (data_mem == nullptr) {
        andes::global_free(desc_mem);
        return nullptr;
    }

    auto* node = static_cast<AggTreeNode<E, D>*>(desc_mem);
    for (uint32_t k = 0u; k < D; ++k) {
        node->fanouts[k] = fanouts_in[k];
        node->strides[k] = strides_tmp[k];
    }
    node->data       = static_cast<E*>(data_mem);
    node->total_size = total;
    // Zero-init the data buffer so unwritten leaves read as the zero T
    // (matches Phase 1's view-slot semantics — empty leaves contribute
    // zero, the walker treats them as no-data).
    char* raw = static_cast<char*>(data_mem);
    const uint64_t bytes = total * sizeof(E);
    for (uint64_t i = 0; i < bytes; ++i) raw[i] = 0;
    return node;
}

template<typename E, uint32_t D>
__device__ inline uint64_t
AggTreeNode<E, D>::leaf_offset(const uint64_t (&hierarchy)[D]) const {
    uint64_t offset = 0ULL;
    #pragma unroll
    for (uint32_t k = 0u; k < D; ++k) {
        andes_assert(hierarchy[k] < fanouts[k],
                     "AggTreeNode::leaf_offset: hierarchy[", k, "]=", hierarchy[k],
                     " out of range [0, ", fanouts[k], ")\n");
        offset += hierarchy[k] * strides[k];
    }
    return offset;
}

template<typename E, uint32_t D>
__device__ inline E&
AggTreeNode<E, D>::leaf_slot(const uint64_t (&hierarchy)[D]) {
    return data[leaf_offset(hierarchy)];
}

}  // namespace andes

#endif  // ANDES_AGG_TREE_NODE_CUH
