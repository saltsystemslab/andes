// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file warp.cuh
 * @brief andes::warp — warp-cooperative building blocks for warp-per-worker
 * code (block<32> frontier/recurse entries, hand-written device loops).
 *
 * Unless noted, a function is warp-collective over `mask` (default: the lanes
 * active at the call): every lane in `mask` must call it with the same mask.
 * Functions marked "full warp" need all 32 lanes.
 *
 *   compact(pred, x, dst, &cursor)        ballot-compaction into a global buffer
 *   compact_local(pred, x, dst, cursor)   same, warp-uniform register cursor
 *   argmax(v, i, valid) / argmin(...)     value + index, ties -> smaller index (full warp)
 *   first_lane(pred) / last_lane(pred)    lane id or -1
 *   find_first(arr, n, pred, stride)      first i (in [0, n)) with pred(arr[i*stride]) or n
 *   find_last(arr, n, pred, stride)       last such i, or n if none (trail scans)
 *   inclusive_scan / exclusive_scan / sum (full warp)
 *   lane0_write(dst, v) / lane0_run(f)    lane 0 writes / runs, then __syncwarp(mask)
 */
#ifndef ANDES_UTILS_WARP_CUH
#define ANDES_UTILS_WARP_CUH

#include <cuda_runtime.h>
#include <cstdint>

namespace andes {
namespace warp {

constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ uint32_t lane_id() {
    uint32_t l;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}
/// Bits of the lanes below this one.
__device__ __forceinline__ uint32_t lanemask_lt() {
    uint32_t m;
    asm volatile("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

template <typename T>
__device__ __forceinline__ T broadcast(T v, int src_lane, unsigned mask = __activemask()) {
    return __shfl_sync(mask, v, src_lane);
}

/// Lowest / highest lane of `mask` whose pred is true, or -1.
__device__ __forceinline__ int first_lane(bool pred, unsigned mask = __activemask()) {
    const unsigned b = __ballot_sync(mask, pred);
    return b ? __ffs(b) - 1 : -1;
}
__device__ __forceinline__ int last_lane(bool pred, unsigned mask = __activemask()) {
    const unsigned b = __ballot_sync(mask, pred);
    return b ? 31 - __clz(b) : -1;
}

/**
 * @brief Ballot-compaction: lanes with `pred` append `x` to `dst` at
 * consecutive slots reserved with ONE atomicAdd on `*cursor` (global or shared).
 * Lane order is preserved. Returns this lane's slot, or UINT32_MAX if !pred.
 * Returns via `*total_out` (optional) the number appended by the warp.
 */
template <typename T>
__device__ __forceinline__ uint32_t compact(bool pred, const T& x, T* dst, uint32_t* cursor,
                                            unsigned mask = __activemask(), uint32_t* total_out = nullptr) {
    const unsigned b = __ballot_sync(mask, pred);
    const uint32_t n = (uint32_t)__popc(b);
    const int leader = __ffs(mask) - 1;
    uint32_t base = 0;
    if (lane_id() == (uint32_t)leader && n != 0) base = atomicAdd(cursor, n);
    base = __shfl_sync(mask, base, leader);
    if (total_out) *total_out = n;
    if (!pred) return UINT32_MAX;
    const uint32_t slot = base + (uint32_t)__popc(b & lanemask_lt());
    dst[slot] = x;
    return slot;
}

/**
 * @brief Compaction into a warp-private buffer with a warp-uniform register
 * cursor (every lane holds the same value; it advances by the count). No
 * atomics. Returns this lane's slot or UINT32_MAX.
 */
template <typename T>
__device__ __forceinline__ uint32_t compact_local(bool pred, const T& x, T* dst, uint32_t& cursor,
                                                  unsigned mask = __activemask()) {
    const unsigned b = __ballot_sync(mask, pred);
    const uint32_t slot = cursor + (uint32_t)__popc(b & lanemask_lt());
    cursor += (uint32_t)__popc(b);
    if (!pred) return UINT32_MAX;
    dst[slot] = x;
    return slot;
}

template <typename T>
struct value_index {
    T value;
    uint32_t index;   // UINT32_MAX when no lane had a valid candidate
};

namespace detail {
template <bool Max, typename T>
__device__ __forceinline__ value_index<T> arg_extreme(T v, uint32_t idx, bool valid) {
    if (!valid) idx = UINT32_MAX;
    for (int o = 16; o > 0; o >>= 1) {
        const T ov = __shfl_xor_sync(FULL_MASK, v, o);
        const uint32_t oi = __shfl_xor_sync(FULL_MASK, idx, o);
        bool take;
        if (oi == UINT32_MAX) take = false;
        else if (idx == UINT32_MAX) take = true;
        else if (Max ? (ov > v) : (ov < v)) take = true;
        else if (ov == v) take = oi < idx;
        else take = false;
        if (take) { v = ov; idx = oi; }
    }
    return value_index<T>{v, idx};
}
}  // namespace detail

/// Full warp: the largest `v` among lanes with `valid` and its index (ties ->
/// smaller index). Every lane gets the result; index UINT32_MAX if none valid.
template <typename T>
__device__ __forceinline__ value_index<T> argmax(T v, uint32_t index, bool valid = true) {
    return detail::arg_extreme<true>(v, index, valid);
}
/// Full warp: the smallest `v` (see argmax).
template <typename T>
__device__ __forceinline__ value_index<T> argmin(T v, uint32_t index, bool valid = true) {
    return detail::arg_extreme<false>(v, index, valid);
}

/// Full warp: inclusive / exclusive prefix sums and the warp total.
template <typename T>
__device__ __forceinline__ T inclusive_scan(T v) {
    const uint32_t lane = lane_id();
    for (int o = 1; o < 32; o <<= 1) {
        const T n = __shfl_up_sync(FULL_MASK, v, o);
        if (lane >= (uint32_t)o) v += n;
    }
    return v;
}
template <typename T>
__device__ __forceinline__ T exclusive_scan(T v, T* total = nullptr) {
    const T incl = inclusive_scan(v);
    if (total) *total = __shfl_sync(FULL_MASK, incl, 31);
    return incl - v;
}
template <typename T>
__device__ __forceinline__ T sum(T v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

/**
 * @brief First i in [0, n) with pred(arr[i * stride]), scanning 32 entries per
 * step; n if none. Collective over `mask`'s lanes (they split each step).
 */
template <typename T, typename Pred>
__device__ __forceinline__ uint32_t find_first(const T* arr, uint32_t n, Pred pred, uint32_t stride = 1,
                                               unsigned mask = __activemask()) {
    const uint32_t lanes = (uint32_t)__popc(mask);
    const uint32_t rank = (uint32_t)__popc(mask & lanemask_lt());
    for (uint32_t base = 0; base < n; base += lanes) {
        const uint32_t i = base + rank;
        const bool hit = i < n && pred(arr[(uint64_t)i * stride]);
        const unsigned b = __ballot_sync(mask, hit);
        if (b) {
            const int src = __ffs(b) - 1;
            return __shfl_sync(mask, i, src);
        }
    }
    return n;
}

/**
 * @brief Last i in [0, n) with pred(arr[i * stride]), scanning from the end
 * (e.g. a trail scan back to the most recent decision); n if none.
 */
template <typename T, typename Pred>
__device__ __forceinline__ uint32_t find_last(const T* arr, uint32_t n, Pred pred, uint32_t stride = 1,
                                              unsigned mask = __activemask()) {
    const uint32_t lanes = (uint32_t)__popc(mask);
    const uint32_t rank = (uint32_t)__popc(mask & lanemask_lt());
    for (uint32_t top = n; top > 0;) {
        const uint32_t span = top < lanes ? top : lanes;
        const bool in = rank < span;
        const uint32_t i = top - 1 - rank;              // rank 0 = highest index
        const bool hit = in && pred(arr[(uint64_t)i * stride]);
        const unsigned b = __ballot_sync(mask, hit);
        if (b) {
            const int src = __ffs(b) - 1;               // lowest rank = highest index
            return __shfl_sync(mask, i, src);
        }
        top -= span;
    }
    return n;
}

/// Lane 0 of `mask` stores v to *dst, then the warp syncs, so every lane in
/// `mask` sees the write (shared or global memory written by this warp).
template <typename T>
__device__ __forceinline__ void lane0_write(T* dst, const T& v, unsigned mask = __activemask()) {
    if (lane_id() == (uint32_t)(__ffs(mask) - 1)) *dst = v;
    __syncwarp(mask);
}
/// Lane 0 of `mask` runs f(), then the warp syncs.
template <typename F>
__device__ __forceinline__ void lane0_run(F&& f, unsigned mask = __activemask()) {
    if (lane_id() == (uint32_t)(__ffs(mask) - 1)) f();
    __syncwarp(mask);
}

}  // namespace warp
}  // namespace andes

#endif  // ANDES_UTILS_WARP_CUH
