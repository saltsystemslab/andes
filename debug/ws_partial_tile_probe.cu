// Multi-warp Regime-2 GATE probe (work-stealing Phase 3c-multiwarp, risk R1) — v2.
//
// v1 failed on ALL sizes incl full-256 (no idle lanes) using cg::reduce, which
// suggested the failure was cg::reduce's own shared-scratch needs rather than the
// tile.sync() / idle-sibling question. v2 ISOLATES the variables:
//
//   testA_sync_full<BS>   : whole block is ONE tiled_partition<BS> (BS==blockDim),
//                           tile.sync() only, NO reduce, NO idle lanes.
//                           -> is a multi-warp tile.sync() over the whole block ok?
//   testB_sync_partial<BS>: 256-thread block, lanes [0,BS) form tiled_partition<BS>
//                           and tile.sync() (data-dependent count); lanes [BS,256)
//                           idle at __syncthreads(). NO reduce.
//                           -> is a SUB-block multi-warp tile.sync() ok with idle siblings?
//   testC_reduce_full<BS> : whole block one tile, cg::reduce (the v1 case w/o idle).
//                           -> isolate whether cg::reduce itself is the problem.
//
// Communication across the tile uses a __shared__ relay + tile.sync() (no reduce)
// so a broken barrier corrupts the relayed value. Correct result is deterministic.

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace cg = cooperative_groups;

// A: whole block == one BS-wide tile (BS == blockDim.x). sync() only.
template <uint32_t BS>
__global__ void testA_sync_full(uint32_t n, unsigned long long* out, unsigned long long* mm) {
    __shared__ unsigned long long relay[256];
    auto tile = cg::tiled_partition<BS>(cg::this_thread_block());
    if ((uint32_t)tile.thread_rank() != threadIdx.x) atomicAdd(mm, 1ull);
    unsigned long long acc = threadIdx.x;
    for (uint32_t k = 0; k < n; ++k) {
        relay[threadIdx.x] = acc + k;
        tile.sync();
        uint32_t left = (threadIdx.x + BS - 1) % BS;
        acc = relay[left];
        tile.sync();
    }
    if (threadIdx.x == 0) atomicAdd(out, acc);
}

// B: 256-thread block; lanes [0,BS) form a SUB-block tile, [BS,256) idle.
template <uint32_t BS>
__global__ void testB_sync_partial(uint32_t n, unsigned long long* out, unsigned long long* mm) {
    __shared__ unsigned long long relay[256];
    for (uint32_t k = 0; k < n; ++k) {
        if (threadIdx.x < BS) {
            auto tile = cg::tiled_partition<BS>(cg::this_thread_block());
            if ((uint32_t)tile.thread_rank() != threadIdx.x) atomicAdd(mm, 1ull);
            relay[threadIdx.x] = threadIdx.x + k;
            tile.sync();
            uint32_t left = (threadIdx.x + BS - 1) % BS;
            unsigned long long v = relay[left];
            tile.sync();
            if (tile.thread_rank() == 0) relay[255] = v;  // park a token
        }
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(out, relay[255]);
        __syncthreads();
    }
}

// C: whole block one tile, cg::reduce (isolates reduce vs sync).
template <uint32_t BS>
__global__ void testC_reduce_full(uint32_t n, unsigned long long* out, unsigned long long* mm) {
    auto tile = cg::tiled_partition<BS>(cg::this_thread_block());
    if ((uint32_t)tile.thread_rank() != threadIdx.x) atomicAdd(mm, 1ull);
    for (uint32_t k = 0; k < n; ++k) {
        unsigned long long r = cg::reduce(tile, (unsigned long long)threadIdx.x,
                                          cg::plus<unsigned long long>());
        tile.sync();
        if (threadIdx.x == 0) atomicAdd(out, r);
    }
}

template <typename K>
static bool run(const char* label, K kern, uint32_t grid, uint32_t block, uint32_t n) {
    unsigned long long *d_out=nullptr, *d_mm=nullptr;
    cudaMalloc(&d_out, 8); cudaMalloc(&d_mm, 8);
    cudaMemset(d_out, 0, 8); cudaMemset(d_mm, 0, 8);
    kern<<<grid, block>>>(n, d_out, d_mm);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned long long h_out=0, h_mm=0;
    cudaMemcpy(&h_out, d_out, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_mm,  d_mm,  8, cudaMemcpyDeviceToHost);
    bool launched = (e == cudaSuccess);
    printf("  %-22s grid=%-4u block=%-4u -> out=%-16llu mismatch=%-6llu launch=%s\n",
           label, grid, block, h_out, h_mm, launched ? "ok" : cudaGetErrorString(e));
    cudaFree(d_out); cudaFree(d_mm);
    return launched && h_mm == 0;
}

int main() {
    printf("=== ws_partial_tile_probe v2: isolate multi-warp tile.sync vs reduce vs idle ===\n");
    bool ok = true;
    printf("-- A: whole-block tile, sync only (BS==blockDim) --\n");
    ok &= run("A_sync_full<64>",   testA_sync_full<64>,   512, 64,  100);
    ok &= run("A_sync_full<128>",  testA_sync_full<128>,  512, 128, 100);
    ok &= run("A_sync_full<256>",  testA_sync_full<256>,  512, 256, 100);
    printf("-- B: sub-block tile + idle siblings, sync only (block=256) --\n");
    ok &= run("B_sync_partial<64>",  testB_sync_partial<64>,  512, 256, 100);
    ok &= run("B_sync_partial<128>", testB_sync_partial<128>, 512, 256, 100);
    printf("-- C: whole-block tile, cg::reduce (BS==blockDim) --\n");
    ok &= run("C_reduce_full<64>",  testC_reduce_full<64>,  512, 64,  100);
    ok &= run("C_reduce_full<128>", testC_reduce_full<128>, 512, 128, 100);
    ok &= run("C_reduce_full<256>", testC_reduce_full<256>, 512, 256, 100);
    printf("=== mismatch/launch summary: %s (see synccheck for barrier divergence) ===\n",
           ok ? "all-clean" : "FAILURES");
    return ok ? 0 : 1;
}
