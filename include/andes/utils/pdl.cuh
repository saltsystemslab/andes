// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file pdl.cuh
 * @brief Host-side programmatic dependent launch (PDL) for Andes' host launches.
 *
 * PDL (sm_90+) lets a kernel launched with ProgrammaticStreamSerialization start
 * while the previous kernel on the stream still runs; the dependent executes
 * `griddepcontrol.wait` before touching shared state, which blocks until the
 * previous kernel has completed and its writes are visible. Correctness is that of
 * plain stream order; the launch latency overlaps the predecessor.
 *
 * Andes uses it only between its own host launches whose predecessor is a seed
 * (submit) kernel -- a single-block kernel that launches no children -- so the
 * dependency is never on a grid with device-launched work still in flight:
 *   seed -> seed        (back-to-back submit() calls)
 *   seed -> controller  (submit() then launch_tasks())
 * Both dependents wait at their top (submit_with_future_kernel, round 0 of
 * executor_main_kernel). Enabled only when the device AND the kernel's binary are
 * sm_90+ (a pre-sm_90 binary has no griddepcontrol.wait). -DANDES_PDL=0 disables.
 */
#ifndef ANDES_PDL_CUH
#define ANDES_PDL_CUH

#include <cuda_runtime.h>
#include <unordered_map>

#ifndef ANDES_PDL
#define ANDES_PDL 1
#endif

namespace andes {
namespace pdl {

/// True when the last Andes host launch on the default stream was a seed kernel.
inline bool& last_launch_was_seed() { static bool v = false; return v; }

/// PDL usable for `kernel`: device sm_90+ and the kernel's binary sm_90+ (cached).
inline bool usable(const void* kernel) {
#if ANDES_PDL
    static int device_ok = -1;
    if (device_ok < 0) {
        int dev = 0, major = 0;
        device_ok = (cudaGetDevice(&dev) == cudaSuccess &&
                     cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                     major >= 9) ? 1 : 0;
        (void)cudaGetLastError();
    }
    if (device_ok != 1) return false;
    static std::unordered_map<const void*, bool> cache;
    auto it = cache.find(kernel);
    if (it != cache.end()) return it->second;
    cudaFuncAttributes fa{};
    const bool ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.binaryVersion >= 90;
    (void)cudaGetLastError();
    cache.emplace(kernel, ok);
    return ok;
#else
    (void)kernel;
    return false;
#endif
}

/// Launch `kernel<<<grid, block>>>(args...)` on the default stream, programmatically
/// dependent on the previous launch when that was a seed kernel and PDL is usable.
template<typename... KParams, typename... Args>
inline void launch(void (*kernel)(KParams...), dim3 grid, dim3 block, Args&&... args) {
    if (last_launch_was_seed() && usable(reinterpret_cast<const void*>(kernel))) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0; cfg.stream = 0;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, kernel, static_cast<KParams>(args)...) == cudaSuccess) return;
        (void)cudaGetLastError();
    }
    kernel<<<grid, block>>>(static_cast<KParams>(args)...);
}

}  // namespace pdl
}  // namespace andes

/// Device side: a programmatically-launched kernel waits here for its predecessor;
/// a kernel calls ANDES_PDL_TRIGGER() to let its own dependent start launching.
#if ANDES_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define ANDES_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define ANDES_PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#else
#define ANDES_PDL_WAIT() ((void)0)
#define ANDES_PDL_TRIGGER() ((void)0)
#endif

#endif  // ANDES_PDL_CUH
