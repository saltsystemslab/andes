/**
 * @file gallatin_2104_repro.cu
 * @brief Minimal reproducer: does `global_malloc(2104)` overlap with a
 *        subsequent `global_malloc(768)`?
 *
 * Mirrors the exact alloc sequence that crashed VariableFloatBitwiseStable
 * (DetAggregateView::allocate at 2104 bytes, then out_buf at 768 bytes)
 * without any Andes machinery — no views, no leaves, no executors. If
 * this reports overlap, it's a gallatin bug. If it doesn't, the bug is
 * elsewhere in the Andes finalize path.
 *
 * Builds standalone with one .cu file. Run with no args.
 */
#include <andes/utils/global_allocator.cuh>
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

struct Result {
    uint64_t view_addr;
    uint64_t view_size_req;
    uint64_t out_addr;
    uint64_t out_size_req;
    int64_t  delta;       // out_addr - view_addr
    int      overlap;     // 1 if out_addr lies in [view_addr, view_addr+view_size_req)
};

__global__ void k_repro_alloc(Result* r) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // Same sizes that DetAggregateView::allocate + finalize emit on
    // VariableFloatBitwiseStable: 56-byte view header + 128 × 16 = 2104,
    // then 192 × 4 = 768 for out_buf.
    constexpr uint64_t view_bytes = 2104ULL;
    constexpr uint64_t out_bytes  = 768ULL;

    void* view = andes::global_malloc(view_bytes);
    void* out  = andes::global_malloc(out_bytes);

    r->view_addr     = reinterpret_cast<uint64_t>(view);
    r->view_size_req = view_bytes;
    r->out_addr      = reinterpret_cast<uint64_t>(out);
    r->out_size_req  = out_bytes;
    r->delta         = static_cast<int64_t>(r->out_addr)
                     - static_cast<int64_t>(r->view_addr);
    r->overlap = (r->out_addr >= r->view_addr
               && r->out_addr <  r->view_addr + view_bytes) ? 1 : 0;
}

// Repro WITH some allocate/free traffic between the two big allocs,
// mimicking the leaf-buf path: alloc view, then alloc N small bufs,
// then alloc out_buf, then free the small bufs.
__global__ void k_repro_with_traffic(Result* r, uint32_t n_small,
                                     uint32_t small_bytes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    constexpr uint64_t view_bytes = 2104ULL;
    constexpr uint64_t out_bytes  = 768ULL;

    void* view = andes::global_malloc(view_bytes);

    constexpr uint32_t MAX_SMALL = 256;
    void* small[MAX_SMALL];
    for (uint32_t i = 0; i < n_small && i < MAX_SMALL; ++i) {
        small[i] = andes::global_malloc(small_bytes);
    }

    void* out  = andes::global_malloc(out_bytes);

    // Free small bufs so the repro doesn't leak into subsequent runs.
    for (uint32_t i = 0; i < n_small && i < MAX_SMALL; ++i) {
        if (small[i] != nullptr) andes::global_free(small[i]);
    }
    if (view != nullptr) andes::global_free(view);
    if (out  != nullptr) andes::global_free(out);

    r->view_addr     = reinterpret_cast<uint64_t>(view);
    r->view_size_req = view_bytes;
    r->out_addr      = reinterpret_cast<uint64_t>(out);
    r->out_size_req  = out_bytes;
    r->delta         = static_cast<int64_t>(r->out_addr)
                     - static_cast<int64_t>(r->view_addr);
    r->overlap = (r->out_addr >= r->view_addr
               && r->out_addr <  r->view_addr + view_bytes) ? 1 : 0;
}

}  // namespace

int main() {
    // Use the same gallatin init Andes tests do.
    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, /*seed=*/42);

    Result* d_r;
    cudaMallocManaged(&d_r, sizeof(Result));

    // ── Variant A: no traffic between the two allocs.
    *d_r = {};
    k_repro_alloc<<<1, 1>>>(d_r);
    cudaDeviceSynchronize();
    printf("== Variant A (no traffic): view=0x%lx (req=%lu)  out=0x%lx (req=%lu)  delta=%ld  overlap=%d\n",
           (unsigned long)d_r->view_addr, (unsigned long)d_r->view_size_req,
           (unsigned long)d_r->out_addr,  (unsigned long)d_r->out_size_req,
           (long)d_r->delta, d_r->overlap);

    // ── Variant B: with small leaf-style traffic between the two allocs.
    //    96 small 16-byte allocs to mimic the per-leaf bufs in VariableFloat.
    *d_r = {};
    k_repro_with_traffic<<<1, 1>>>(d_r, /*n_small=*/96, /*small_bytes=*/16);
    cudaDeviceSynchronize();
    printf("== Variant B (96×16B traffic): view=0x%lx  out=0x%lx  delta=%ld  overlap=%d\n",
           (unsigned long)d_r->view_addr,
           (unsigned long)d_r->out_addr,
           (long)d_r->delta, d_r->overlap);

    // ── Variant C: 96 small 12-byte allocs (rounds up to 16 in gallatin).
    *d_r = {};
    k_repro_with_traffic<<<1, 1>>>(d_r, /*n_small=*/96, /*small_bytes=*/12);
    cudaDeviceSynchronize();
    printf("== Variant C (96×12B traffic): view=0x%lx  out=0x%lx  delta=%ld  overlap=%d\n",
           (unsigned long)d_r->view_addr,
           (unsigned long)d_r->out_addr,
           (long)d_r->delta, d_r->overlap);

    cudaFree(d_r);

    printf("\nIf any 'overlap=1' line appears, gallatin returned a second\n");
    printf("allocation that lies inside the first's still-live region —\n");
    printf("that's the gallatin bug. If all overlap=0, the bug is\n");
    printf("Andes-side (size mismatch, stale pointer, or segment race).\n");

    return 0;
}
