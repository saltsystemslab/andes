#pragma once
// ws_ring.cuh — minimal MPMC FIFO ring for the WS-fused-pipeline kernel.
//
// A per-worker ring of POD stage records. Ring-ordering (release/acquire on a
// per-slot ready flag; CAS-advanced head/tail) is the proven scheme from the
// feat/work-stealing branch's WSRing, reduced to the three primitives the
// pipeline kernel uses: push / bulk_claim / read_claimed. Backing storage
// (buf, ready) is allocated by the caller (cudaMalloc in tests, global_malloc /
// an executor-owned pool in the integrated path) — the struct is a plain POD so
// it can be filled on the host and memcpy'd to device, or built on device.
//
// Capacity MUST be a power of two (bitmask indexing, not modulo).

#include <cstdint>

namespace andes {

template <typename T>
struct WSRing {
    T*                 buf      = nullptr;   ///< [capacity]
    int*               ready    = nullptr;   ///< [capacity] per-slot publish flag
    unsigned long long capacity = 0;         ///< power of two
    unsigned long long head     = 0;         ///< consumer claim cursor
    unsigned long long tail     = 0;         ///< producer claim cursor

    __device__ unsigned long long mask() const { return capacity - 1; }

    /// Producer. Returns false iff full (caller must size capacity so this never
    /// happens on the hot path). CAS-advances tail only when there is room, so a
    /// false return never burns a slot index.
    __device__ bool push(const T& t) {
        unsigned long long idx;
        for (;;) {
            unsigned long long tl = atomicAdd(&tail, 0ull);
            unsigned long long h  = atomicAdd(&head, 0ull);
            if ((tl - h) >= capacity) return false;
            if (atomicCAS(&tail, tl, tl + 1ull) == tl) { idx = tl; break; }
        }
        unsigned long long slot = idx & mask();
        buf[slot] = t;
        __threadfence();                     // publish payload before ready flag
        atomicExch(&ready[slot], 1);
        return true;
    }

    /// Claim up to `want` contiguous slots in ONE head CAS; *n = granted count
    /// (0 if observably empty, possibly < want near the tail). Amortises the
    /// head atomic over a whole block's worth of records.
    __device__ unsigned long long bulk_claim(uint32_t want, uint32_t* n) {
        for (;;) {
            unsigned long long h = atomicAdd(&head, 0ull);
            unsigned long long t = atomicAdd(&tail, 0ull);
            if (h >= t) { *n = 0; return 0; }
            unsigned long long avail = t - h;
            uint32_t grant = (avail < (unsigned long long)want) ? (uint32_t)avail : want;
            if (atomicCAS(&head, h, h + grant) != h) continue;   // lost race, retry
            *n = grant;
            return h;                          // base absolute index of the run
        }
    }

    /// Materialise one claimed slot: acquire-spin its ready flag, read, reset.
    /// `idx` is an absolute index from bulk_claim.
    __device__ T read_claimed(unsigned long long idx) {
        unsigned long long slot = idx & mask();
        while (atomicAdd(&ready[slot], 0) == 0) __threadfence();  // acquire
        __threadfence();
        T v = buf[slot];
        atomicExch(&ready[slot], 0);           // reset for ring reuse
        return v;
    }
};

/// atomicSub for uint64 (no native u64 atomicSub): add the two's complement.
__device__ __forceinline__ void ws_atomic_sub_u64(unsigned long long* p, unsigned long long v) {
    atomicAdd(p, (unsigned long long)0 - v);
}

} // namespace andes
