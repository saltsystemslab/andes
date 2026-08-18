// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file block_reduce.cuh
 * @brief Block-wide (task-team-wide) tree reduction primitive.
 *
 * `andes::reduce_block<Reducer>(ctx, value)` reduces `value` across all
 * threads in the calling task's block team (BS == Context::block_size). It
 * uses cooperative_groups::reduce on the BS-wide tile partition; the result
 * is broadcast to every thread in the team via the cg::reduce contract.
 *
 * Reducer contract: a struct/type providing
 *   - static T identity()                — neutral element (only used when
 *                                          callers extend this; cg::reduce
 *                                          does not consume it itself)
 *   - static T combine(T a, T b)         — associative combine
 *
 * commit() is intentionally unused here — block-reduce stays in registers /
 * shared memory and never atomically writes a global accumulator.
 *
 * Constraints: BS must be a power of two ≤ 32 (the cooperative_groups::reduce
 * tile-size limit). The static_assert keeps unsupported configurations off
 * the build instead of silently producing wrong answers; multi-warp block
 * sizes need a smem-staged cross-warp fold and can be added when there's a
 * real caller for them.
 */

#pragma once

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace andes {

template <typename Reducer, typename Context, typename T>
__device__ T reduce_block(Context& ctx, T value) {
    constexpr uint32_t BS = Context::block_size;

    static_assert((BS & (BS - 1)) == 0 && BS <= 32,
        "andes::reduce_block currently requires Context::block_size to be a "
        "power of two ≤ 32. Multi-warp block sizes need a smem cross-warp "
        "fold — file an issue if you need one.");

    if constexpr (BS == 1) {
        return value;
    } else {
        auto team = ctx.get_block_team();
        return cooperative_groups::reduce(team, value,
            [] __device__ (T a, T b) { return Reducer::combine(a, b); });
    }
}

}  // namespace andes
