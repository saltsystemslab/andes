// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file phase_profile.cuh
 * @brief Named on-device phase timers (clock64) for CDP tail-launched work.
 *
 * NSight Compute cannot profile device-launched kernels -- and in Andes ALL
 * wave/frontier/executor work is CDP tail-launched, so ncu sees only the host
 * boot kernel. This gives the productized version of the in-kernel clock64()
 * phase counters the ANNS experience report fell back on: wrap a region of a
 * device functor in ANDES_PHASE_SCOPE(id) and the accumulated per-phase cycle
 * totals (and hit counts) are read back and printed after launch_tasks().
 *
 *   // in a device functor:
 *   { ANDES_PHASE_SCOPE(0); ... distance loads ...; }
 *   { ANDES_PHASE_SCOPE(1); ... beam merge ...; }
 *   // host, after exec->launch_tasks():
 *   const char* names[] = {"dist", "merge"};
 *   andes::phase_profile_report(names);
 *
 * Enable with -DANDES_PHASE_PROFILE (CMake option ANDES_PHASE_PROFILE=ON). When
 * off, ANDES_PHASE_SCOPE expands to nothing and report()/reset() are no-ops --
 * zero cost, no counters compiled in. clock64() is a per-SM cycle counter, so
 * totals are approximate and best read as a RELATIVE phase breakdown (which is
 * exactly what you want to find the hot phase), not absolute wall time.
 *
 * Counters live in inline __device__ arrays (one definition across TUs). Include
 * explicitly; not pulled into <andes/andes.cuh>.
 */

#ifndef ANDES_PHASE_PROFILE_CUH
#define ANDES_PHASE_PROFILE_CUH

#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#ifndef ANDES_PHASE_MAX
#define ANDES_PHASE_MAX 32
#endif

namespace andes {

#ifdef ANDES_PHASE_PROFILE

// Accumulated device-cycle totals and hit counts per phase id. inline __device__
// gives a single definition shared across all translation units.
inline __device__ unsigned long long g_andes_phase_cycles[ANDES_PHASE_MAX] = {};
inline __device__ unsigned long long g_andes_phase_hits[ANDES_PHASE_MAX]   = {};

/// RAII scope: accumulates clock64() cycles for phase `id` over its lifetime.
/// clock64()/atomicAdd are device builtins -- guarded with __CUDA_ARCH__ so the
/// __device__ method bodies parse cleanly in nvcc's host compilation pass.
struct phase_timer {
    int id;
    unsigned long long start;
    __device__ explicit phase_timer(int i) : id(i), start(0) {
#if defined(__CUDA_ARCH__)
        asm volatile("" ::: "memory");   // don't let the compiler hoist work past the start read
        start = (unsigned long long)clock64();
        asm volatile("" ::: "memory");
#endif
    }
    __device__ ~phase_timer() {
#if defined(__CUDA_ARCH__)
        asm volatile("" ::: "memory");   // ...or sink it past the end read
        unsigned long long end = (unsigned long long)clock64();
        asm volatile("" ::: "memory");
        atomicAdd(&g_andes_phase_cycles[id], end - start);
        atomicAdd(&g_andes_phase_hits[id], 1ull);
#endif
    }
};

#define ANDES_PHASE_CONCAT_(a, b) a##b
#define ANDES_PHASE_CONCAT(a, b) ANDES_PHASE_CONCAT_(a, b)
/// Time the enclosing block under phase `id` (a compile-time index < ANDES_PHASE_MAX).
#define ANDES_PHASE_SCOPE(id) \
    ::andes::phase_timer ANDES_PHASE_CONCAT(_andes_pt_, __LINE__)((id))

/// Print accumulated per-phase cycle totals + hit counts (call after
/// launch_tasks()). `names` is optional (ANDES_PHASE_MAX entries, or nullptr).
inline void phase_profile_report(const char* const* names = nullptr) {
    unsigned long long cyc[ANDES_PHASE_MAX];
    unsigned long long hit[ANDES_PHASE_MAX];
    cudaMemcpyFromSymbol(cyc, g_andes_phase_cycles, sizeof(cyc));
    cudaMemcpyFromSymbol(hit, g_andes_phase_hits, sizeof(hit));
    unsigned long long total = 0;
    for (int i = 0; i < ANDES_PHASE_MAX; ++i) total += cyc[i];
    std::printf("=== ANDES_PHASE_PROFILE (device clock64 cycles) ===\n");
    for (int i = 0; i < ANDES_PHASE_MAX; ++i) {
        if (hit[i] == 0) continue;
        double pct = total ? 100.0 * (double)cyc[i] / (double)total : 0.0;
        const char* nm = (names && names[i]) ? names[i] : "";
        std::printf("  phase[%2d] %-18s cycles=%-16llu hits=%-12llu (%5.1f%%)\n",
                    i, nm, cyc[i], hit[i], pct);
    }
}

/// Zero all phase counters (for bracketing / repeated runs).
inline void phase_profile_reset() {
    unsigned long long z[ANDES_PHASE_MAX] = {};
    cudaMemcpyToSymbol(g_andes_phase_cycles, z, sizeof(z));
    cudaMemcpyToSymbol(g_andes_phase_hits, z, sizeof(z));
}

#else  // ANDES_PHASE_PROFILE off -> everything compiles out

#define ANDES_PHASE_SCOPE(id) ((void)0)
inline void phase_profile_report(const char* const* = nullptr) {}
inline void phase_profile_reset() {}

#endif  // ANDES_PHASE_PROFILE

}  // namespace andes

#endif  // ANDES_PHASE_PROFILE_CUH
