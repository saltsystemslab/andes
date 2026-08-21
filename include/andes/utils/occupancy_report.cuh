// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_OCCUPANCY_REPORT_CUH
#define ANDES_OCCUPANCY_REPORT_CUH

// Host-side occupancy / shared-memory diagnostics.
//
// When a flow underperforms, the usual cause is that the launched kernel is
// register- or smem-limited and only a couple of blocks land on each SM. This
// header turns the CUDA occupancy API into an actionable report: for any
// __global__ kernel + its launch config it prints registers/thread, the static
// and dynamic shared memory per block, spill (local) bytes, the achievable
// resident blocks/SM, the theoretical occupancy, and — crucially — *which*
// resource is the binding limiter, so the user knows what to turn down.
//
// Everything here is host-only and never launches a kernel; the queries are
// static properties of the compiled cubin + the requested launch config. The
// Executor calls report_kernel() for its core kernels from print_stats() under
// ANDES_STATS, but the API is public so a flow or a user can query any kernel.

#include <cstdio>
#include <cstddef>
#include <cuda_runtime.h>

namespace andes {

struct KernelOccupancy {
    bool        ok            = false;
    int         block_size    = 0;
    int         num_regs      = 0;   // registers / thread
    size_t      static_smem   = 0;   // per-block, compiler-reserved __shared__
    size_t      dyn_smem      = 0;   // per-block, requested at launch
    size_t      local_smem    = 0;   // per-thread spill (local memory) — bad if >0
    int         max_threads   = 0;   // kernel's own max threads/block (__launch_bounds__)
    int         active_blocks = 0;   // resident blocks/SM at this config
    int         sm_count      = 0;
    int         max_warps_sm  = 0;   // hardware warp slots per SM
    float       occupancy     = 0.f; // achieved warps / max warps  (0..1)
    const char* limiter       = "unknown";
};

// Query static attributes + achievable occupancy for `fn` at the given block
// size and dynamic shared-memory bytes. `fn` must be a host-visible __global__
// symbol (take its address in host code). Never launches; safe to call anytime.
template <typename KernelFn>
__host__ inline KernelOccupancy analyze_kernel(KernelFn fn, int block_size,
                                               size_t dyn_smem, int device = -1) {
    KernelOccupancy o;
    o.block_size = block_size;
    o.dyn_smem   = dyn_smem;

    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) return o;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return o;
    o.sm_count     = prop.multiProcessorCount;
    o.max_warps_sm = prop.maxThreadsPerMultiProcessor / prop.warpSize;

    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) return o;
    o.num_regs    = attr.numRegs;
    o.static_smem = attr.sharedSizeBytes;
    o.local_smem  = attr.localSizeBytes;
    o.max_threads = attr.maxThreadsPerBlock;

    int active = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, block_size,
                                                      dyn_smem) != cudaSuccess)
        return o;
    o.active_blocks = active;

    const int warps_per_block = block_size / prop.warpSize;
    const int active_warps    = active * warps_per_block;
    o.occupancy = o.max_warps_sm ? (float)active_warps / (float)o.max_warps_sm : 0.f;

    // Identify the binding limiter using only exact facts + the real occupancy
    // API (no register/smem allocation-granularity guessing):
    //   * thread/warp slots is an exact ceiling (maxThreads / block_size);
    //     if we already hit it, occupancy is maxed for this block size.
    //   * otherwise, re-query at zero dynamic smem — if that lifts blocks/SM,
    //     dynamic shared memory is (part of) the wall.
    //   * otherwise the wall is registers (or static smem / spills, which also
    //     show up as fewer blocks and are visible in the printed columns).
    const int warp_ceiling = prop.maxThreadsPerMultiProcessor / block_size;
    if (active >= warp_ceiling) {
        o.limiter = "block/warp slots (occupancy maxed for this block size)";
    } else {
        int active_no_dyn = active;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_no_dyn, fn,
                                                      block_size, 0);
        if (active_no_dyn > active)
            o.limiter = "dynamic shared memory";
        else if (o.local_smem > 0)
            o.limiter = "registers (with spills — see spill column)";
        else
            o.limiter = "registers";
    }

    o.ok = true;
    return o;
}

// Print the once-per-report device header (SM count + per-SM resource limits).
__host__ inline void print_occupancy_header(int device = -1) {
    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) return;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return;
    printf("\n=== Andes Kernel Occupancy (device %d: %s, %d SMs) ===\n",
           device, prop.name, prop.multiProcessorCount);
    printf("  Per-SM limits: %d threads (%d warps), %d regs, %zu B smem\n",
           prop.maxThreadsPerMultiProcessor,
           prop.maxThreadsPerMultiProcessor / prop.warpSize,
           prop.regsPerMultiprocessor,
           (size_t)prop.sharedMemPerMultiprocessor);
    printf("  %-30s %5s %6s %14s %10s %7s  %s\n",
           "kernel", "regs", "spill", "smem(st+dyn)", "blocks/SM", "occ", "limiter");
}

// Print one kernel's row (from a prior analyze_kernel()).
__host__ inline void print_occupancy_row(const char* name, const KernelOccupancy& o) {
    if (!o.ok) {
        printf("  %-30s %5s (attributes unavailable)\n", name, "?");
        return;
    }
    char smem_col[32];
    snprintf(smem_col, sizeof(smem_col), "%zu+%zu", o.static_smem, o.dyn_smem);
    printf("  %-30s %5d %6zu %14s %10d %6.1f%%  %s\n",
           name, o.num_regs, o.local_smem, smem_col,
           o.active_blocks, o.occupancy * 100.0f, o.limiter);
}

// Print a row from PRE-COMPUTED numbers (used for kernels whose attributes were
// captured elsewhere — e.g. the typed flow kernels queried device-side at their
// CDP launch). Occupancy is derived from blocks/SM and the device's warp slots.
__host__ inline void print_occupancy_row_raw(const char* name, int num_regs,
                                             size_t spill, size_t static_smem,
                                             size_t dyn_smem, int active_blocks,
                                             int block_size, unsigned long long launches,
                                             int device = -1) {
    float occ = 0.f;
    if (device < 0) cudaGetDevice(&device);
    cudaDeviceProp prop;
    if (device >= 0 && cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.maxThreadsPerMultiProcessor > 0)
        occ = (float)(active_blocks * block_size) / (float)prop.maxThreadsPerMultiProcessor;
    char smem_col[32];
    snprintf(smem_col, sizeof(smem_col), "%zu+%zu", static_smem, dyn_smem);
    char note[32];
    snprintf(note, sizeof(note), "x%llu launch%s", launches, launches == 1 ? "" : "es");
    printf("  %-30s %5d %6zu %14s %10d %6.1f%%  %s\n",
           name, num_regs, spill, smem_col, active_blocks, occ * 100.0f, note);
}

// Convenience: analyze `fn` and print its row in one call.
template <typename KernelFn>
__host__ inline KernelOccupancy report_kernel(const char* name, KernelFn fn,
                                              int block_size, size_t dyn_smem,
                                              int device = -1) {
    KernelOccupancy o = analyze_kernel(fn, block_size, dyn_smem, device);
    print_occupancy_row(name, o);
    return o;
}

__host__ inline void print_occupancy_footer() {
    printf("================================================================\n");
}

}  // namespace andes

#endif  // ANDES_OCCUPANCY_REPORT_CUH
