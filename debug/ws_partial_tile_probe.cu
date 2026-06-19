// Multi-warp probe v4 — the decisive test for bs in {64,128} support.
//
// Established so far:
//   v2: active tile [0,bs) syncs while idle lanes [bs,256) do NOTHING -> BROKEN.
//   v3: ALL lanes in an active tile, each tile syncs independently -> CLEAN.
// Open question that decides whether bs in {64,128} can run via sentinel-padded
// full batches: if idle lanes [bs,256) CONSTRUCT tiled_partition<bs>(this_thread_
// block()) at the SAME point as the active tile but then do NOT call .sync(),
// is the active tile's .sync() clean? (I.e. is the BLOCK-COLLECTIVE part only the
// CONSTRUCTION, after which each tile's .sync() is independent?)
//
// If CLEAN: bs in {64,128} are implementable — every team (real or idle-sentinel)
//   constructs the tile uniformly; real teams run the body, idle teams construct
//   + return. The full-batch-padding multi-warp design works.
// If BROKEN: the body's internal tiled_partition construction is itself a moving
//   block-collective that idle teams can't align with an opaque body -> bs in
//   {64,128} cannot run in a fixed 256-wide block; honest hard limitation.
//
// testD: lanes [0,bs) construct + sync (data-dependent count, like a real body);
//        lanes [bs,256) construct the SAME tiled_partition<bs> then go straight to
//        the wave __syncthreads() WITHOUT syncing the tile.

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace cg = cooperative_groups;

template <uint32_t BS>
__global__ void testD(uint32_t n, unsigned long long* out, unsigned long long* mm) {
    __shared__ unsigned long long relay[256];
    for (uint32_t k = 0; k < n; ++k) {
        // EVERY block thread constructs the partition at the same point.
        auto tile = cg::tiled_partition<BS>(cg::this_thread_block());
        if (threadIdx.x < BS) {
            // active tile: matches a real body — verify rank, sync a data-dependent
            // number of times, relay through shared so a broken barrier corrupts.
            if ((uint32_t)tile.thread_rank() != threadIdx.x) atomicAdd(mm, 1ull);
            unsigned long long acc = threadIdx.x;
            uint32_t rounds = 1u + (k % 3u);
            for (uint32_t r = 0; r < rounds; ++r) {
                relay[threadIdx.x] = acc + r;
                tile.sync();
                acc = relay[(threadIdx.x + BS - 1) % BS];
                tile.sync();
            }
            if (threadIdx.x == 0) relay[255] = acc;
        }
        // idle lanes [BS,256) CONSTRUCTED the tile above but do NOT .sync() it.
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(out, relay[255]);
        __syncthreads();
    }
}

template <typename K>
static bool run(const char* label, K kern, uint32_t grid, uint32_t block, uint32_t n) {
    unsigned long long *d_out=nullptr,*d_mm=nullptr;
    cudaMalloc(&d_out,8); cudaMalloc(&d_mm,8); cudaMemset(d_out,0,8); cudaMemset(d_mm,0,8);
    kern<<<grid,block>>>(n,d_out,d_mm);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned long long ho=0,hm=0;
    cudaMemcpy(&ho,d_out,8,cudaMemcpyDeviceToHost); cudaMemcpy(&hm,d_mm,8,cudaMemcpyDeviceToHost);
    bool ok = (e==cudaSuccess) && hm==0;
    printf("  %-22s grid=%-4u block=%-4u -> out=%-16llu mismatch=%-4llu launch=%s\n",
           label, grid, block, ho, hm, e==cudaSuccess?"ok":cudaGetErrorString(e));
    cudaFree(d_out); cudaFree(d_mm);
    return ok;
}

int main() {
    printf("=== ws_partial_tile_probe v4: idle lanes CONSTRUCT tile but don't sync ===\n");
    bool ok = true;
    ok &= run("D_construct-idle-64",  testD<64>,  512, 256, 100);
    ok &= run("D_construct-idle-128", testD<128>, 512, 256, 100);
    printf("=== %s ===\n", ok ? "OK (construct-only padding works -> bs 64/128 implementable)"
                              : "FAILED (body's internal construct is a moving collective -> bs 64/128 cannot run in 256-block)");
    return ok ? 0 : 1;
}
