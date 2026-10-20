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

/// Warp-aggregated reservation with a PER-THREAD VARIABLE count.
///
/// Each active lane asks for `my_count` contiguous slots from the shared
/// global counter `*counter`; the warp issues a SINGLE `atomicAdd` of the
/// warp's total and every lane receives the base offset of its own slot
/// range (`warp_base + exclusive_prefix(my_count)`). This is the
/// contention-free "collect" / reducer pattern (OpenCilk reducers,
/// ParlayLib `collect`/`pack`): N per-element atomics that all hammer one
/// counter collapse into one atomic per warp.
///
/// Contrast with `warp_coalesced_atomic_add_u32`, which requires a UNIFORM
/// per-thread increment. Here each lane may reserve a different count
/// (e.g. a task emitting a data-dependent number of children).
///
/// Correctness requirements:
///   - Active lanes must form a contiguous low-lane prefix (0..k). This
///     holds for Andes wide-task threads: logical tids map to contiguous
///     physical lanes and only the tail warp is partial (low-lane
///     contiguous). Lane 0 (the leader) is always active.
///   - All participating lanes must be reconverged at the call site
///     (no divergence through this function — it is straight-line).
__device__ inline uint32_t warp_reserve_u32(uint32_t* counter, uint32_t my_count) {
    const uint32_t mask = __activemask();
    const uint32_t lane = threadIdx.x & 31u;

    // Hillis-Steele inclusive prefix scan of my_count over the (contiguous)
    // active lanes. For a contiguous low mask, lane (L-off) is active
    // whenever L-off >= 0, so the guarded add is always well-defined.
    uint32_t incl = my_count;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t up = __shfl_up_sync(mask, incl, off);
        if (lane >= off) incl += up;
    }

    const uint32_t hi     = __popc(mask) - 1u;                 // highest active lane
    const uint32_t total  = __shfl_sync(mask, incl, hi);       // warp total
    const uint32_t leader = __ffs(mask) - 1u;                  // lowest active lane

    uint32_t warp_base = 0;
    if (lane == leader) warp_base = atomicAdd(counter, total);
    warp_base = __shfl_sync(mask, warp_base, leader);

    return warp_base + (incl - my_count);  // warp_base + exclusive prefix
}

/// General-mask variant of warp_reserve_u32: correct for ANY active-lane
/// mask (not just a contiguous low prefix), for call sites where lanes reach
/// the reservation divergently (e.g. frontier `reserve()` inside a data-
/// dependent loop). Every active lane walks ALL set bits of the mask (the same
/// popcount(mask) iterations on every lane, so each __shfl_sync is executed by
/// the full mask), accumulating the warp total and this lane's exclusive
/// prefix. Holes in the mask are handled; no sm_80-only intrinsics, so it also
/// builds for sm_70. One atomicAdd per warp regardless of divergence.
__device__ inline uint32_t warp_reserve_any_u32(uint32_t* counter, uint32_t my_count) {
    const uint32_t mask = __activemask();
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t total = 0, excl = 0;
    uint32_t m = mask;
    while (m) {
        const uint32_t s = __ffs(m) - 1u;
        m &= m - 1u;
        const uint32_t v = __shfl_sync(mask, my_count, s);
        total += v;
        if (s < lane) excl += v;
    }
    const uint32_t leader = __ffs(mask) - 1u;
    uint32_t base = 0;
    if (lane == leader) base = atomicAdd(counter, total);
    base = __shfl_sync(mask, base, leader);
    return base + excl;
}

/// Signed convenience wrapper for callers whose counter is `int*`
/// (e.g. frontier / output-buffer sizes). Semantics identical to the
/// unsigned version above.
__device__ inline int warp_reserve_i32(int* counter, int my_count) {
    return static_cast<int>(
        warp_reserve_u32(reinterpret_cast<uint32_t*>(counter),
                         static_cast<uint32_t>(my_count)));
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
