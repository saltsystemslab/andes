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
#ifdef ANDES_STATS
#include <map>
#include <vector>
#include <utility>
#include <algorithm>
#endif

namespace andes {

struct KernelOccupancy {
    bool        ok            = false;
    int         block_size    = 0;
    int         num_regs      = 0;   // registers / thread
    size_t      static_smem   = 0;   // per-block, compiler-reserved __shared__
    size_t      dyn_smem      = 0;   // per-block, requested at launch
    size_t      local_smem    = 0;   // per-thread spill (local memory) — bad if >0
    int         max_threads   = 0;   // kernel's own max threads/block (__launch_bounds__)
    int         active_blocks = 0;   // resident blocks/SM at this config (STATIC ceiling)
    int         possible_blocks = 0; // resident blocks/SM at ZERO dyn smem (reg/blocksize max)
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
    // "possible" = resident blocks/SM the kernel's registers + block size allow
    // with ZERO dynamic smem. This is the ceiling a smem-free launch (.smem<0>())
    // could reach; the gap to what actually ran is what smem is costing.
    int active_no_dyn = active;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_no_dyn, fn, block_size, 0);
    o.possible_blocks = active_no_dyn;

    const int warp_ceiling = prop.maxThreadsPerMultiProcessor / block_size;
    if (active >= warp_ceiling) {
        o.limiter = "block/warp slots (occupancy maxed for this block size)";
    } else {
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

#ifdef ANDES_STATS
// Real-occupancy verdict. The struct is defined here (complete type needed by the
// row printers + advice below); occ_verdict() is defined after the CDP probe
// further down — inline, same TU, so a prototype here suffices.
struct OccVerdict {
    int   achieved = 0;   // real resident blocks/SM (min of static-at-smem and CDP ceiling)
    int   possible = 0;   // register/blocksize max at 0 dyn smem
    float occ_pct  = 0.f; // achieved warps / max warps  (%)
    bool  smem_cap = false;  // achieved < possible with dyn_smem>0 -> smem is the wall
    int   lost     = 0;   // possible - achieved (blocks/SM lost to smem)
};
__host__ inline OccVerdict occ_verdict(int theo_at_smem, int possible, int block_size,
                                       size_t dyn_smem, int device = -1);   // defined after the probe

// Report-wide accumulator behind the end-of-report summary line.
struct OccSummary { int rows = 0; int warnings = 0; float worst_occ = 1e9f; char worst_name[48] = {0}; };
__host__ inline OccSummary& occ_summary_state() { static OccSummary s; return s; }

// Actionable advice for one kernel row: shared-memory cap, register spill, and a
// register/low-occupancy note. `is_generic` selects the fix wording (generic vs
// typed); `advise_lowocc` suppresses the low-occ note for controller kernels
// (whose low occupancy is by design). Returns #warnings printed and feeds the
// report-wide summary.
// smem_used: -1 unknown (no runtime evidence), 0 = allocator provably never
// touched (definitive → the fix is safe), 1 = smem actually used (cap unavoidable
// via the lever). Populated under ANDES_STATS from was_used() at the kernel.
__host__ inline int print_occ_advice(const OccVerdict& v, int regs, size_t spill,
                                     size_t dyn_smem, bool is_generic, bool advise_lowocc,
                                     const char* name, int smem_used = -1) {
    int w = 0;
    if (v.smem_cap) {
        const char* lever = is_generic ? "lowering Builder::smem_bytes()"
                                       : ".smem<0>() before .finalize()";
        if (smem_used == 0)
            printf("      ⚠ occupancy %d/%d blk/SM: reserved %zu B dynamic smem but NEVER "
                   "touched it — %s recovers %d blk/SM (verified safe here).\n",
                   v.achieved, v.possible, dyn_smem, lever, v.lost);
        else if (smem_used == 1)
            printf("      ⚠ occupancy %d/%d blk/SM: %zu B dynamic smem is in use — capped by the "
                   "CDP penalty (%d blk/SM lost); unavoidable without a host-launched executor.\n",
                   v.achieved, v.possible, dyn_smem, v.lost);
        else
            printf("      ⚠ occupancy %d/%d blk/SM: losing %d to %zu B dynamic smem (CDP). Use %s "
                   "if this flow never calls ctx.allocate().\n",
                   v.achieved, v.possible, v.lost, dyn_smem, lever);
        ++w;
    }
    if (spill > 0) {
        printf("      ⚠ %zu B register spill to local memory — simplify the functor / cut "
               "live state (spills hit every access).\n", spill);
        ++w;
    }
    if (advise_lowocc && !v.smem_cap && v.occ_pct < 50.f) {
        if (is_generic)
            printf("      ⚠ %.1f%% occupancy: heavy generic dispatch kernel (%d regs -> %d "
                   "blk/SM). transform/filter/close chains use the lighter typed fast path; "
                   "for_each/subflow/aggregate stages run here by design.\n",
                   v.occ_pct, regs, v.achieved);
        else
            printf("      ⚠ %.1f%% occupancy: register-bound (%d regs -> %d blk/SM). Reduce "
                   "the functor's live state or block size to raise it.\n",
                   v.occ_pct, regs, v.achieved);
        ++w;
    }
    OccSummary& s = occ_summary_state();
    ++s.rows; s.warnings += w;
    if (v.occ_pct < s.worst_occ) {
        s.worst_occ = v.occ_pct;
        snprintf(s.worst_name, sizeof(s.worst_name), "%s", name);
    }
    return w;
}

// Print + reset the report-wide occupancy summary (call once at the report end).
__host__ inline void print_occ_summary() {
    OccSummary& s = occ_summary_state();
    if (s.rows == 0) return;
    if (s.warnings == 0)
        printf("  ✓ occupancy: all %d launched kernels healthy (worst %.1f%%).\n",
               s.rows, s.worst_occ);
    else
        printf("  ⚠ occupancy summary: %d warning(s) across %d kernels; worst %.1f%% (%s).\n",
               s.warnings, s.rows, s.worst_occ, s.worst_name);
    s = OccSummary{};
}
#endif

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
           "kernel", "regs", "spill", "smem(st+dyn)",
#ifdef ANDES_STATS
           "blk/SM a/p",   // a=achieved (CDP-measured), p=possible (reg/blocksize max @0 smem)
#else
           "blocks/SM",
#endif
           "occ", "limiter/note");
}

// Print one kernel's row (from a prior analyze_kernel()). Under ANDES_STATS the
// blocks/SM column is achieved/possible (achieved = CDP-measured) and a smem
// warning is emitted when occupancy is capped by dynamic-smem reservation.
__host__ inline void print_occupancy_row(const char* name, const KernelOccupancy& o,
                                         bool is_generic = false, bool advise = true) {
    if (!o.ok) {
        printf("  %-30s %5s (attributes unavailable)\n", name, "?");
        return;
    }
    char smem_col[32];
    snprintf(smem_col, sizeof(smem_col), "%zu+%zu", o.static_smem, o.dyn_smem);
#ifdef ANDES_STATS
    OccVerdict v = occ_verdict(o.active_blocks, o.possible_blocks, o.block_size, o.dyn_smem);
    char blk[24]; snprintf(blk, sizeof(blk), "%d/%d", v.achieved, v.possible);
    printf("  %-30s %5d %6zu %14s %10s %6.1f%%  %s\n",
           name, o.num_regs, o.local_smem, smem_col, blk, v.occ_pct, o.limiter);
    print_occ_advice(v, o.num_regs, o.local_smem, o.dyn_smem, is_generic, advise, name);
#else
    (void)is_generic; (void)advise;
    printf("  %-30s %5d %6zu %14s %10d %6.1f%%  %s\n",
           name, o.num_regs, o.local_smem, smem_col,
           o.active_blocks, o.occupancy * 100.0f, o.limiter);
#endif
}

// Print a row from PRE-COMPUTED numbers (used for kernels whose attributes were
// captured elsewhere — e.g. the typed flow kernels queried device-side at their
// CDP launch). Occupancy is derived from blocks/SM and the device's warp slots.
__host__ inline void print_occupancy_row_raw(const char* name, int num_regs,
                                             size_t spill, size_t static_smem,
                                             size_t dyn_smem, int active_blocks,
                                             int possible_blocks,
                                             int block_size, unsigned long long launches,
                                             int device = -1, int smem_used = -1,
                                             unsigned long long cycles = 0,
                                             unsigned long long total_cycles = 0) {
    char smem_col[32];
    snprintf(smem_col, sizeof(smem_col), "%zu+%zu", static_smem, dyn_smem);
    char note[64];
    if (total_cycles > 0 && cycles > 0)   // time attribution: share of typed GPU-cycles
        snprintf(note, sizeof(note), "x%llu, %.0f%% cyc", launches,
                 100.0 * (double)cycles / (double)total_cycles);
    else
        snprintf(note, sizeof(note), "x%llu launch%s", launches, launches == 1 ? "" : "es");
#ifdef ANDES_STATS
    OccVerdict v = occ_verdict(active_blocks, possible_blocks, block_size, dyn_smem, device);
    char blk[24]; snprintf(blk, sizeof(blk), "%d/%d", v.achieved, v.possible);
    printf("  %-30s %5d %6zu %14s %10s %6.1f%%  %s\n",
           name, num_regs, spill, smem_col, blk, v.occ_pct, note);
    // typed fast-path kernel (is_generic=false); its .smem<N>() fix applies.
    print_occ_advice(v, num_regs, spill, dyn_smem, /*is_generic=*/false, /*advise=*/true,
                     name, smem_used);
#else
    (void)smem_used;
    float occ = 0.f;
    if (device < 0) cudaGetDevice(&device);
    cudaDeviceProp prop;
    if (device >= 0 && cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.maxThreadsPerMultiProcessor > 0)
        occ = (float)(active_blocks * block_size) / (float)prop.maxThreadsPerMultiProcessor;
    (void)possible_blocks;
    printf("  %-30s %5d %6zu %14s %10d %6.1f%%  %s\n",
           name, num_regs, spill, smem_col, active_blocks, occ * 100.0f, note);
#endif
}

// Convenience: analyze `fn` and print its row in one call.
template <typename KernelFn>
__host__ inline KernelOccupancy report_kernel(const char* name, KernelFn fn,
                                              int block_size, size_t dyn_smem,
                                              int device = -1,
                                              bool is_generic = false, bool advise = true) {
    KernelOccupancy o = analyze_kernel(fn, block_size, dyn_smem, device);
    print_occupancy_row(name, o, is_generic, advise);
    return o;
}

__host__ inline void print_occupancy_footer() {
    printf("================================================================\n");
}

#ifdef ANDES_STATS
// ── CDP achieved-occupancy probe ────────────────────────────────────────────
// No CUDA API reports the occupancy a DEVICE-launched (CDP) grid actually gets:
// cudaOccupancyMaxActiveBlocksPerMultiprocessor returns the STATIC ceiling, but
// a CDP grid that reserves ANY dynamic shared memory is capped below it on some
// arches (Hopper sm_90: reserving even unused smem drops 8->6; Blackwell sm_120:
// no penalty). See andes_database/TYPED_RUN_KERNEL_OPT.md. To report the REAL
// number we launch a lean reserve-only probe through the same fire-and-forget
// path the typed kernels use and measure peak resident blocks/SM via a
// %smid + clock64 sweep line. Cached per (block_size, dyn_smem).
namespace occ_probe_detail {
struct PRec { unsigned smid; unsigned long long t0, t1; };

template <int = 0>
__global__ void probe_child(PRec* rec, int cap, int spin) {
    unsigned long long t0 = clock64();
    unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    int a = (int)threadIdx.x;
    for (int i = 0; i < spin; ++i) a = a * 1103515245 + 12345;
    if (a == 0x7fffffff) rec[0].smid = (unsigned)a;   // keep the loop live
    if (threadIdx.x == 0 && (int)blockIdx.x < cap)
        rec[blockIdx.x] = { s, t0, (unsigned long long)clock64() };
}
template <int = 0>
__global__ void probe_parent(PRec* rec, int cap, int grid, int bs, unsigned smem, int spin) {
    if (threadIdx.x == 0)
        probe_child<><<<grid, bs, smem, cudaStreamFireAndForget>>>(rec, cap, spin);
}
}  // namespace occ_probe_detail

// Measured real max resident blocks/SM for a CDP grid at (block_size, dyn_smem)
// on this GPU. Returns -1 on any failure (caller falls back to the static value).
__host__ inline int measure_cdp_achieved_blocks(int block_size, size_t dyn_smem,
                                                int device = -1) {
    if (block_size <= 0) return -1;
    static std::map<unsigned long long, int> cache;
    const unsigned long long ck =
        ((unsigned long long)(unsigned)block_size << 32) ^ (unsigned long long)dyn_smem;
    auto it = cache.find(ck);
    if (it != cache.end()) return it->second;

    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return -1;

    int theo = prop.maxThreadsPerMultiProcessor / block_size;
    if (prop.maxBlocksPerMultiProcessor > 0 && prop.maxBlocksPerMultiProcessor < theo)
        theo = prop.maxBlocksPerMultiProcessor;
    if (theo < 1) theo = 1;
    int grid = prop.multiProcessorCount * theo * 4;     // ~4 waves so a full wave overlaps
    const int CAP = 16384; if (grid > CAP) grid = CAP;

    using occ_probe_detail::PRec;
    PRec* d = nullptr;
    if (cudaMalloc(&d, sizeof(PRec) * (size_t)grid) != cudaSuccess) { cache[ck] = -1; return -1; }
    if (dyn_smem > 48u * 1024u)   // opt-in to large dynamic smem so the probe matches
        cudaFuncSetAttribute(occ_probe_detail::probe_child<>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_smem);

    // One probe launch -> median (across SMs) peak resident blocks; -1 on failure.
    auto one = [&]() -> int {
        cudaMemset(d, 0, sizeof(PRec) * (size_t)grid);
        occ_probe_detail::probe_parent<><<<1, 1>>>(d, grid, grid, block_size,
                                                   (unsigned)dyn_smem, 200000);
        if (cudaDeviceSynchronize() != cudaSuccess) return -1;
        std::vector<PRec> rec((size_t)grid);
        cudaMemcpy(rec.data(), d, sizeof(PRec) * (size_t)grid, cudaMemcpyDeviceToHost);
        std::map<unsigned, std::vector<std::pair<unsigned long long, unsigned long long>>> bysm;
        for (auto& r : rec) if (r.t1 > r.t0) bysm[r.smid].push_back({ r.t0, r.t1 });
        std::vector<int> pk;
        for (auto& kv : bysm) {
            std::vector<std::pair<unsigned long long, int>> ev;
            for (auto& p : kv.second) { ev.push_back({ p.first, 1 }); ev.push_back({ p.second, -1 }); }
            std::sort(ev.begin(), ev.end());
            int c = 0, m = 0; for (auto& e : ev) { c += e.second; if (c > m) m = c; } pk.push_back(m);
        }
        std::sort(pk.begin(), pk.end());
        return pk.empty() ? -1 : pk[pk.size() / 2];
    };

    // Median of 3 runs so a momentarily busy/noisy GPU can't skew the number.
    int r0 = one(), r1 = one(), r2 = one();
    cudaFree(d);
    int a[3] = { r0, r1, r2 };
    std::sort(a, a + 3);
    const int res = a[1];   // median (a[1] is -1 only if >=2 runs failed)
    cache[ck] = res;
    return res;
}

// Fuse the static ceiling at the launched smem (theo_at_smem, from the occupancy
// API) with the register/blocksize ceiling at 0 smem (possible) and the MEASURED
// CDP ceiling into the real achieved blocks/SM + a shared-memory verdict.
// (OccVerdict is declared above analyze_kernel's consumers.)
__host__ inline OccVerdict occ_verdict(int theo_at_smem, int possible, int block_size,
                                       size_t dyn_smem, int device) {
    OccVerdict v;
    v.possible = possible;
    int achieved = theo_at_smem;
    const int cdp = measure_cdp_achieved_blocks(block_size, dyn_smem, device);
    if (cdp > 0 && cdp < achieved) achieved = cdp;    // CDP dyn-smem penalty binds
    if (achieved < 1) achieved = theo_at_smem;
    v.achieved = achieved;
    v.lost = (possible > achieved) ? (possible - achieved) : 0;
    v.smem_cap = (dyn_smem > 0) && (v.lost > 0);
    if (device < 0) cudaGetDevice(&device);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
        prop.maxThreadsPerMultiProcessor > 0)
        v.occ_pct = (float)(achieved * block_size) /
                    (float)prop.maxThreadsPerMultiProcessor * 100.f;
    return v;
}
#endif  // ANDES_STATS

}  // namespace andes

#endif  // ANDES_OCCUPANCY_REPORT_CUH
