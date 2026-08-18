// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file warp_atomic.cuh
 * @brief Warp-coalesced atomic helpers.
 *
 * `warp_coalesced_atomic_sub_u32` replaces a hot-path
 * `atomicSub(addr, per_thread_dec)` that every thread in a warp would
 * otherwise execute against the same global counter. Within the warp,
 * one leader does a single `atomicSub(addr, popc(activemask) * dec)`
 * and broadcasts the result via `__shfl_sync`; each thread reconstructs
 * the value it would have observed under the original per-thread
 * race (using its rank inside the active mask). This preserves the
 * "exactly one thread sees prev == dec" invariant that callers use to
 * detect the last-decrementor, but cuts the atomic traffic on the
 * counter's cache line by up to 32x when all 32 lanes are active.
 *
 * Constraints:
 *   - All participating threads must be reconverged at the call site
 *     (e.g. inside a uniform `if (block_rank == 0)` branch). The mask
 *     is queried via `__activemask()`, so threads diverged earlier
 *     are correctly excluded but threads that share a control-flow
 *     edge will coalesce together.
 *   - `per_thread_dec` must be uniform across the warp (compile-time
 *     constant or a uniform runtime value). Non-uniform deltas would
 *     desync the leader's `popc * dec` accounting from per-lane ranks.
 */

#pragma once

#include <cstdint>

namespace andes {

/// Per-thread coalesced version of `atomicSub(addr, per_thread_dec)`.
/// Returns the value each thread would have observed had it done
/// the atomicSub independently, preserving caller race semantics.
__device__ inline uint32_t warp_coalesced_atomic_sub_u32(
    uint32_t* addr, uint32_t per_thread_dec)
{
    const uint32_t mask   = __activemask();
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t leader = __ffs(mask) - 1u;
    const uint32_t rank   = __popc(mask & ((1u << lane) - 1u));
    const uint32_t total  = __popc(mask) * per_thread_dec;

    uint32_t prev_warp = 0;
    if (lane == leader) {
        prev_warp = atomicSub(addr, total);
    }
    prev_warp = __shfl_sync(mask, prev_warp, leader);

    // Reconstruct the per-thread "prev" as if each lane had done
    // atomicSub(addr, per_thread_dec) serially in rank order.
    return prev_warp - rank * per_thread_dec;
}

/// Per-thread coalesced version of `atomicAdd(addr, per_thread_inc)`.
/// Returns the value each thread would have observed under serial-by-
/// rank-in-mask ordering of the original per-thread atomicAdds. Cuts
/// contention on a hot global counter by up to 32x.
///
/// Same constraints as the sub variant: all participating threads must
/// be reconverged at the call site, and `per_thread_inc` must be uniform
/// across the warp.
__device__ inline uint32_t warp_coalesced_atomic_add_u32(
    uint32_t* addr, uint32_t per_thread_inc)
{
    const uint32_t mask   = __activemask();
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t leader = __ffs(mask) - 1u;
    const uint32_t rank   = __popc(mask & ((1u << lane) - 1u));
    const uint32_t total  = __popc(mask) * per_thread_inc;

    uint32_t prev_warp = 0;
    if (lane == leader) {
        prev_warp = atomicAdd(addr, total);
    }
    prev_warp = __shfl_sync(mask, prev_warp, leader);
    return prev_warp + rank * per_thread_inc;
}

/// 64-bit variant for queue tail counters (`uint64_t n_tasks`).
__device__ inline uint64_t warp_coalesced_atomic_add_u64(
    unsigned long long* addr, unsigned long long per_thread_inc)
{
    const uint32_t mask   = __activemask();
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t leader = __ffs(mask) - 1u;
    const uint32_t rank   = __popc(mask & ((1u << lane) - 1u));
    const unsigned long long total =
        static_cast<unsigned long long>(__popc(mask)) * per_thread_inc;

    unsigned long long prev_warp = 0;
    if (lane == leader) {
        prev_warp = atomicAdd(addr, total);
    }
    // 64-bit shfl: split into hi/lo and reassemble.
    uint32_t lo = static_cast<uint32_t>(prev_warp);
    uint32_t hi = static_cast<uint32_t>(prev_warp >> 32);
    lo = __shfl_sync(mask, lo, leader);
    hi = __shfl_sync(mask, hi, leader);
    prev_warp = (static_cast<unsigned long long>(hi) << 32) | lo;
    return prev_warp + static_cast<unsigned long long>(rank) * per_thread_inc;
}

} // namespace andes
