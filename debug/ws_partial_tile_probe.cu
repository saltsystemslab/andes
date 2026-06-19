// Multi-warp Regime-2 GATE probe v3 — the decisive question for the remainder fix.
//
// v2 established: tiled_partition<bs>(this_thread_block()) for bs in {64,128} is
//   - CORRECT when bs==blockDim (whole-block tile, test A), and
//   - BROKEN when lanes [bs,256) are IDLE (test B, partial participation).
//
// The remaining question that decides the megakernel design: in a 256-thread
// block split into 256/bs ACTIVE tiles where EVERY tile runs the body (NO idle
// lanes — a "full wave"), is it synccheck-clean? If yes, the multi-warp design
// is: run only FULL batches of teams_per_block tasks (all tiles active); carry
// any remainder. If no, sub-block multi-warp is unusable entirely.
//
// testFull<BS>: block=256, tiles = 256/BS, ALL lanes belong to an active tile
//   and run the same body (relay + tile.sync, data-dependent count). No idle lanes.

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace cg = cooperative_groups;

template <uint32_t BS>
__global__ void testFull(uint32_t n, unsigned long long* out, unsigned long long* mm) {
    __shared__ unsigned long long relay[256];
    const uint32_t my_tile  = threadIdx.x / BS;        // 0 .. 256/BS-1
    const uint32_t rank     = threadIdx.x % BS;        // tile-local rank
    auto tile = cg::tiled_partition<BS>(cg::this_thread_block());
    if ((uint32_t)tile.thread_rank() != rank) atomicAdd(mm, 1ull);

    unsigned long long acc = rank;
    for (uint32_t k = 0; k < n; ++k) {
        // data-dependent sync count, ALL tiles active every iteration
        uint32_t rounds = 1u + (k % 3u);
        for (uint32_t r = 0; r < rounds; ++r) {
            relay[threadIdx.x] = acc + r;
            tile.sync();
            uint32_t left_local = (rank + BS - 1) % BS;
            acc = relay[my_tile * BS + left_local];
            tile.sync();
        }
    }
    if (rank == 0) atomicAdd(out, acc);
}

template <typename K>
static bool run(const char* label, K kern, uint32_t grid, uint32_t block, uint32_t n) {
    unsigned long long *d_out=nullptr,*d_mm=nullptr;
    cudaMalloc(&d_out,8); cudaMalloc(&d_mm,8); cudaMemset(d_out,0,8); cudaMemset(d_mm,0,8);
    kern<<<grid,block>>>(n,d_out,d_mm);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned long long ho=0,hm=0;
    cudaMemcpy(&ho,d_out,8,cudaMemcpyDeviceToHost);
    cudaMemcpy(&hm,d_mm,8,cudaMemcpyDeviceToHost);
    bool ok = (e==cudaSuccess) && hm==0;
    printf("  %-20s grid=%-4u block=%-4u -> out=%-16llu mismatch=%-4llu launch=%s\n",
           label, grid, block, ho, hm, e==cudaSuccess?"ok":cudaGetErrorString(e));
    cudaFree(d_out); cudaFree(d_mm);
    return ok;
}

int main() {
    printf("=== ws_partial_tile_probe v3: ALL-tiles-active sub-block multi-warp wave ===\n");
    bool ok = true;
    ok &= run("full-active-64",  testFull<64>,  512, 256, 100);  // 4 tiles, all active
    ok &= run("full-active-128", testFull<128>, 512, 256, 100);  // 2 tiles, all active
    ok &= run("full-active-256", testFull<256>, 512, 256, 100);  // 1 tile == block
    printf("=== %s ===\n", ok ? "OK (full-batch multi-warp waves usable)"
                              : "FAILED (sub-block multi-warp unusable even when all tiles active)");
    return ok ? 0 : 1;
}
