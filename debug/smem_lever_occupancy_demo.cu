/**
 * @file smem_lever_occupancy_demo.cu
 * @brief Validates the .smem<N>() occupancy lever end-to-end on a REAL andes flow.
 *
 * Background (andes_database/TYPED_RUN_KERNEL_OPT.md): a device-launched (CDP2)
 * grid that reserves ANY dynamic shared memory — even unused — is capped below
 * full occupancy (<=7 blocks/SM on sm_90; only smem=0 reaches 8/8). The executor
 * reserves smem_bytes (default 4096) on EVERY typed-kernel launch, so smem-free
 * flows silently lose occupancy. `.smem<0>()` launches the typed kernel with
 * zero dynamic smem, recovering full occupancy.
 *
 * This demo runs the SAME smem-free block<256> transform->close flow twice —
 * once with the default reservation, once with .smem<0>() — and measures the
 * ACHIEVED max resident blocks/SM via a %smid + clock64 sweep-line probe
 * embedded in the transform functor (the theoretical cudaOccupancy API cannot
 * see the CDP runtime quantum, so it must be measured on-device). It PASSES iff
 * the .smem<0>() run reaches the hardware's theoretical max blocks/SM AND is no
 * worse than the default run (on sm_90 you'll see default 6 -> smem<0> 8).
 *
 *   cmake --build . --target smem_lever_occupancy_demo
 *   ./debug/smem_lever_occupancy_demo
 */

#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <map>
#include <algorithm>
#include <chrono>

using namespace andes;
using DemoExecutor = andes::Executor<andes::GpuTaskBase*>;

#define MAXREC 32768
struct Rec { unsigned smid; unsigned long long t0, t1; };
__device__ Rec g_rec[MAXREC];
__device__ unsigned g_grid;   // actual gridDim.x of the typed launch

__device__ __forceinline__ unsigned get_smid() {
    unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s;
}

// for_each producer: spawn `nb` block-cooperative logical tasks (one per block).
struct BlockSpawn {
    uint32_t nb;
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(nb); }
};

// block<256> transform: spins so a full resident wave overlaps, then records
// (smid, start, end) for this block. Calls NO ctx.allocate() -> smem-free, so
// .smem<0>() is correct. Runs inside typed_run_close_blockwise (one task/block).
struct OccProbe {
    int spin;
    template <typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, int) const {
        if (blockIdx.x == 0 && threadIdx.x == 0) g_grid = gridDim.x;
        unsigned long long t = clock64();
        unsigned sm = get_smid();
        int a = (int)threadIdx.x;
        for (int i = 0; i < spin; i++) a = a * 1103515245 + 12345;
        // Record this BLOCK's full lifetime: t0 on its first task, t1 on every
        // task. Robust whether the launch is blockwise (one task/block) or
        // grid-stride (a block runs several tasks). Only thread 0 writes, and a
        // block runs its tasks serially, so no intra-index race.
        if (threadIdx.x == 0 && blockIdx.x < MAXREC) {
            Rec& r = g_rec[blockIdx.x];
            if (r.t1 == 0ULL) { r.t0 = t; r.smid = sm; }
            r.t1 = (unsigned long long)clock64();
        }
        return wrap((uint32_t)a);
    }
};

// Latency-bound smem-free body: each thread pointer-chases a dependent chain of
// cache-missing global loads (a thread stalls hundreds of cycles per load), so
// more resident warps directly hide that latency. This is the case where a
// 6->8 occupancy recovery SHOULD convert to throughput — unlike the ALU-bound
// OccProbe, which saturates the issue pipes at 6 blocks. Records block lifetime
// identically so its achieved occupancy is measured too.
__device__ const uint32_t* g_chase;   // device buffer of "next index" links
struct LatProbe {
    uint32_t n; int steps;
    template <typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, int) const {
        if (blockIdx.x == 0 && threadIdx.x == 0) g_grid = gridDim.x;
        unsigned long long t = clock64();
        unsigned sm = get_smid();
        const uint32_t* buf = g_chase;
        uint32_t p = (blockIdx.x * 256u + threadIdx.x) % n;
        for (int i = 0; i < steps; i++) p = buf[p];   // dependent, L2-missing loads
        if (threadIdx.x == 0 && blockIdx.x < MAXREC) {
            Rec& r = g_rec[blockIdx.x];
            if (r.t1 == 0ULL) { r.t0 = t; r.smid = sm; }
            r.t1 = (unsigned long long)clock64();
        }
        return wrap(p);
    }
};

// Fill the chase buffer: buf[i] = (i + big prime stride) mod n. Each hop lands
// ~32M elements away, so with n*4 (256 MB) >> L2 the chain is a dependent
// long-latency load stream.
__global__ void fill_chase(uint32_t* buf, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        buf[i] = (uint32_t)(((uint64_t)i + 33554467ULL) % n);
}

// Median (across SMs) of the max simultaneously-resident blocks per SM, via a
// clock64-interval sweep line over the per-block (t0,t1) records.
static int median_blocks_per_sm() {
    unsigned grid = 0;
    cudaMemcpyFromSymbol(&grid, g_grid, sizeof(unsigned));
    if (grid == 0 || grid > MAXREC) grid = MAXREC;
    std::vector<Rec> rec(grid);
    cudaMemcpyFromSymbol(rec.data(), g_rec, sizeof(Rec) * grid);
    std::map<unsigned, std::vector<std::pair<unsigned long long, unsigned long long>>> bysm;
    for (auto& r : rec) if (r.t1 > r.t0) bysm[r.smid].push_back({ r.t0, r.t1 });
    std::vector<int> peaks;
    for (auto& kv : bysm) {
        std::vector<std::pair<unsigned long long, int>> ev;
        for (auto& p : kv.second) { ev.push_back({ p.first, 1 }); ev.push_back({ p.second, -1 }); }
        std::sort(ev.begin(), ev.end());
        int c = 0, m = 0;
        for (auto& e : ev) { c += e.second; if (c > m) m = c; }
        peaks.push_back(m);
    }
    std::sort(peaks.begin(), peaks.end());
    return peaks.empty() ? 0 : peaks[peaks.size() / 2];
}

// Run the smem-free block<256> transform->close flow; SmemZero picks .smem<0>()
// vs the default reservation. Returns achieved median blocks/SM.
template <bool SmemZero, typename BodyT>
static int run_probe_flow(DemoExecutor* executor, uint32_t nb, BodyT body) {
    std::vector<Rec> z(nb, Rec{0, 0, 0});
    cudaMemcpyToSymbol(g_rec, z.data(), sizeof(Rec) * nb);
    unsigned zero_grid = 0; cudaMemcpyToSymbol(g_grid, &zero_grid, sizeof(unsigned));
    // body is a template param -> op(body) is dependent, so block/close/smem
    // need the `.template` disambiguator.
    if constexpr (SmemZero) {
        flow(executor).for_each(BlockSpawn{nb})
            .transform(op(body).template block<256>()).template close<256>()
            .template smem<0>().finalize().submit(0);
    } else {
        flow(executor).for_each(BlockSpawn{nb})
            .transform(op(body).template block<256>()).template close<256>()
            .finalize().submit(0);
    }
    executor->launch_tasks();
    cudaDeviceSynchronize();
    return median_blocks_per_sm();
}

// Wall-clock timing of the SAME flow (submit + launch_tasks + sync), averaged
// over `iters` after `warm` warmups. Everything but the .smem<N>() launch arg is
// identical between the two variants, so the delta isolates the occupancy effect
// on throughput. Uses `nb` block<256> tasks (>> resident so it's throughput
// bound); the spin body is a per-thread dependency chain, so extra resident
// warps hide its latency — the case where higher occupancy should pay off.
template <bool SmemZero, typename BodyT>
static double time_probe_flow(DemoExecutor* executor, uint32_t nb, BodyT body,
                              int warm, int iters) {
    auto once = [&]() {
        if constexpr (SmemZero) {
            flow(executor).for_each(BlockSpawn{nb})
                .transform(op(body).template block<256>()).template close<256>()
                .template smem<0>().finalize().submit(0);
        } else {
            flow(executor).for_each(BlockSpawn{nb})
                .transform(op(body).template block<256>()).template close<256>()
                .finalize().submit(0);
        }
        executor->launch_tasks();
        cudaDeviceSynchronize();
    };
    for (int i = 0; i < warm; i++) once();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; i++) once();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main() {
    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int theo = std::min(prop.maxBlocksPerMultiProcessor,
                        prop.maxThreadsPerMultiProcessor / 256);
    uint32_t nb = (uint32_t)prop.multiProcessorCount * (uint32_t)theo * 4u; // ~4 waves
    if (nb > MAXREC) nb = MAXREC;
    const int spin = 400000;

    printf("GPU=%s SMs=%d  theoretical max blocks/SM @256thr = %d  grid(tasks)=%u\n",
           prop.name, prop.multiProcessorCount, theo, nb);

    DemoExecutor* executor = DemoExecutor::generate_on_device(32, 4'000'000, 40'000, 1024);
    uint32_t nb_time = (uint32_t)prop.multiProcessorCount * (uint32_t)theo * 8u; // ~8 waves

    // warm up (JIT / first-launch effects) then measure
    (void)run_probe_flow<false>(executor, nb, OccProbe{spin});

    int def_blocks  = run_probe_flow<false>(executor, nb, OccProbe{spin});
    int zero_blocks = run_probe_flow<true>(executor, nb, OccProbe{spin});
    printf("\n[occupancy]  default 6? %d  .smem<0>() %d  [theoretical %d]  -> %s (%d -> %d)\n",
           def_blocks, zero_blocks, theo,
           zero_blocks > def_blocks ? "RECOVERS" : "matches", def_blocks, zero_blocks);

    // ── (A) ALU-bound body: occupancy is NOT the bottleneck (issue-bound @6 blk) ──
    double a_def  = time_probe_flow<false>(executor, nb_time, OccProbe{spin}, 3, 20);
    double a_zero = time_probe_flow<true>(executor, nb_time, OccProbe{spin}, 3, 20);
    printf("\n[ALU-bound   spin=%d]      default %.3f ms  .smem<0>() %.3f ms  (%.2fx)\n",
           spin, a_def, a_zero, a_def / a_zero);

    // ── (B) LATENCY-bound body: dependent L2-missing loads — occupancy SHOULD pay ──
    uint32_t chase_n = 64u * 1024u * 1024u;             // 256 MB >> L2
    uint32_t* d_chase = nullptr; cudaMalloc(&d_chase, (size_t)chase_n * sizeof(uint32_t));
    fill_chase<<<256, 256>>>(d_chase, chase_n);
    cudaMemcpyToSymbol(g_chase, &d_chase, sizeof(d_chase));
    cudaDeviceSynchronize();
    const int lsteps = 2000;
    int l_def_blk  = run_probe_flow<false>(executor, nb, LatProbe{chase_n, lsteps});
    int l_zero_blk = run_probe_flow<true>(executor, nb, LatProbe{chase_n, lsteps});
    double l_def  = time_probe_flow<false>(executor, nb_time, LatProbe{chase_n, lsteps}, 2, 10);
    double l_zero = time_probe_flow<true>(executor, nb_time, LatProbe{chase_n, lsteps}, 2, 10);
    printf("[LAT-bound   steps=%d]     default %.3f ms  .smem<0>() %.3f ms  (%.2fx)   occ %d -> %d\n",
           lsteps, l_def, l_zero, l_def / l_zero, l_def_blk, l_zero_blk);
    cudaFree(d_chase);

    DemoExecutor::free_on_device(executor);

    printf("\n  Interpretation: occupancy 6->8 pays off only when the kernel is\n"
           "  latency/occupancy-bound (B), not issue/ALU-bound (A).\n");

    bool pass = (zero_blocks == theo) && (zero_blocks >= def_blocks);
    printf("\n  RESULT: %s  (occupancy %d -> %d ; ALU %.2fx, LAT %.2fx wall-clock)\n",
           pass ? "PASS" : "FAIL", def_blocks, zero_blocks, a_def / a_zero, l_def / l_zero);

    return pass ? 0 : 1;
}
