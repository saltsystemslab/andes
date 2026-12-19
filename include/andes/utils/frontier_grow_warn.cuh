// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_FRONTIER_GROW_WARN_CUH
#define ANDES_FRONTIER_GROW_WARN_CUH

// "A frontier outgrew its configured capacity" warning (ANDES_FRONTIER_GROW_WARN,
// default 1). The frontier controller (never the frontier kernel) raises a flag
// the first time a frontier's round outgrows the capacity its .frontier(...)
// capacity functor gave; Executor::wait() prints one generic warning per launch
// that raised it and clears it. The flag lives in mapped pinned host memory,
// so the device writes it directly and the host reads it after the run's
// synchronize with no copy.

#include <cuda_runtime.h>
#include <cstdio>

#ifndef ANDES_FRONTIER_GROW_WARN
#define ANDES_FRONTIER_GROW_WARN 1
#endif

namespace andes {
namespace frontier_warn {

template <int = 0> __device__ unsigned int* grow_flag_dev = nullptr;

struct HostFlag {
    unsigned int* host = nullptr;
    unsigned long long warnings = 0;   // warnings printed so far (tests)
};
inline HostFlag& host_flag() { static HostFlag f; return f; }

// Host, once per process (from executor creation): allocate the mapped flag and
// publish its device address.
inline void init() {
#if ANDES_FRONTIER_GROW_WARN
    auto& f = host_flag();
    if (f.host != nullptr) return;
    unsigned int* h = nullptr;
    if (cudaHostAlloc(&h, sizeof(unsigned int), cudaHostAllocMapped) != cudaSuccess) { (void)cudaGetLastError(); return; }
    *h = 0u;
    unsigned int* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess ||
        cudaMemcpyToSymbol(grow_flag_dev<0>, &d, sizeof(d)) != cudaSuccess) {
        (void)cudaGetLastError(); cudaFreeHost(h); return;
    }
    f.host = h;
#endif
}

// Device (frontier controller only): a frontier outgrew its capacity.
__device__ __forceinline__ void note_grew() {
#if ANDES_FRONTIER_GROW_WARN
    unsigned int* p = grow_flag_dev<0>;
    if (p != nullptr) *reinterpret_cast<volatile unsigned int*>(p) = 1u;
#endif
}

// Host, after the run has synchronized: print once and clear.
inline void check_and_clear() {
#if ANDES_FRONTIER_GROW_WARN
    auto& f = host_flag();
    if (f.host != nullptr && *reinterpret_cast<volatile unsigned int*>(f.host) != 0u) {
        *reinterpret_cast<volatile unsigned int*>(f.host) = 0u;
        ++f.warnings;
        fprintf(stderr, "andes: a frontier exceeded its configured capacity and had to grow; pass a larger "
                        "capacity to .frontier(...) to avoid pause/resume costs (set ANDES_FRONTIER_GROW_WARN=0 "
                        "to silence)\n");
    }
#endif
}

}  // namespace frontier_warn

/// Host: number of "frontier exceeded its configured capacity" warnings printed
/// so far in this process (ANDES_FRONTIER_GROW_WARN).
inline unsigned long long frontier_grow_warnings() { return frontier_warn::host_flag().warnings; }

}  // namespace andes

#endif  // ANDES_FRONTIER_GROW_WARN_CUH
