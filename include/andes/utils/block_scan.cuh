// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file block_scan.cuh
 * @brief Block-wide (task-team-wide) prefix scan primitives.
 *
 * `andes::scan_block<Reducer>(ctx, v)` and
 * `andes::exclusive_scan_block<Reducer>(ctx, v)` perform an in-team prefix
 * scan across the BS == Context::block_size threads of the calling task's
 * block team. Each thread sees its own scan position on return:
 *   inclusive: out[i] = combine(v[0], v[1], ..., v[i])
 *   exclusive: out[i] = combine(identity, v[0], v[1], ..., v[i-1])  (out[0] = identity)
 *
 * Reducer contract (same as ctx.reduce_block):
 *   - static T identity()                — neutral element (used by the
 *                                          exclusive variant as out[0])
 *   - static T combine(T a, T b)         — associative combine
 *
 * Constraints: BS must be a power of two ≤ 32 — same limit as
 * `andes::reduce_block`, set by cooperative_groups scan-on-tile.
 *
 * @note A flow-level `.scan()` operator that materialises results across
 *       tasks (rather than within one task's team) is intentionally not
 *       included here yet. Implementing it cleanly needs the deterministic-
 *       reduce-style per-slot view + a finalisation task; track that as
 *       future work — file an issue if you need it.
 */

#pragma once

#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>

namespace andes {

template <typename Reducer, typename Context, typename T>
__device__ T scan_block(Context& ctx, T value) {
    constexpr uint32_t BS = Context::block_size;

    static_assert((BS & (BS - 1)) == 0 && BS <= 32,
        "andes::scan_block currently requires Context::block_size to be a "
        "power of two ≤ 32. Multi-warp block sizes need a smem cross-warp "
        "fold + propagation pass — file an issue if you need one.");

    if constexpr (BS == 1) {
        return value;
    } else {
        auto team = ctx.get_block_team();
        return cooperative_groups::inclusive_scan(team, value,
            [] __device__ (T a, T b) { return Reducer::combine(a, b); });
    }
}

template <typename Reducer, typename Context, typename T>
__device__ T exclusive_scan_block(Context& ctx, T value) {
    constexpr uint32_t BS = Context::block_size;

    static_assert((BS & (BS - 1)) == 0 && BS <= 32,
        "andes::exclusive_scan_block currently requires Context::block_size "
        "to be a power of two ≤ 32.");

    if constexpr (BS == 1) {
        return Reducer::identity();
    } else {
        auto team = ctx.get_block_team();
        return cooperative_groups::exclusive_scan(team, value,
            [] __device__ (T a, T b) { return Reducer::combine(a, b); });
    }
}

}  // namespace andes
