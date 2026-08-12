// ws_pipeline_proto.cu
// ---------------------------------------------------------------------------
// Standalone prototype for the WS-fused-pipeline initiative (branch
// feat/ws-fused-pipeline). Decoupled probe of a MONOMORPHISED persistent
// work-stealing kernel for  for_each(F0)->for_each(F1)->for_each(F2)
// ->transform(->1)->reduce(sum).
//
// Validated so far (d4067, RTX PRO 6000 Blackwell, sm_120):
//   * ws_pipeline_kernel = 26 regs / STACK:0 / 6 blocks/SM (vs stock
//     process_tasks_kernel 212/UNKNOWN/~1); up to ~30x faster at a billion.
//   * The make-or-break knob is the CUTOFF (expand-vs-serial boundary): a fixed
//     cutoff swings perf 23x on equal work (1M fine records = deque-flooded).
//
// THIS build validates the ADAPTIVE CUTOFF heuristic: pick the largest cutoff L
// in [1, DEPTH-1] whose coarse-record count (prod of fan-outs[0..L-1]) stays
// <= MAX_RECORDS (~128*R). That caps the deque flood while otherwise maximising
// parallelism. cutoff is now a RUNTIME value (c_cutoff) so we can A/B it.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v debug/ws_pipeline_proto.cu -o ws_pipeline_proto
// Run:    ./ws_pipeline_proto                # A/B matrix: shapes x {cutoff 1, 2, auto}
//         ./ws_pipeline_proto 256            # uniform F=256, auto cutoff
//         ./ws_pipeline_proto 256 64         # uniform F=256, weight 64, auto cutoff
//         ./ws_pipeline_proto 4 4 65536 0 1  # F0 F1 F2 W cutoff (cutoff 0=auto)
// ---------------------------------------------------------------------------
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#include <vector>
#include <array>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#define CUDA_CHECK(call) do { cudaError_t _e=(call); if(_e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s at %s:%d: %s\n",#call,__FILE__,__LINE__,cudaGetErrorString(_e)); std::exit(1);} } while(0)

using u64 = unsigned long long;
static constexpr uint32_t DEPTH = 3;   // number of for_each levels
static constexpr u64 LCG_A = 6364136223846793005ULL;
static constexpr u64 LCG_C = 1442695040888963407ULL;

// per-level fan-out + transform weight + RUNTIME cutoff, set per run.
__constant__ uint32_t c_fanout[DEPTH];
__constant__ uint32_t c_weight;
__constant__ uint32_t c_cutoff;

struct Rec { uint32_t level; };   // 4-byte POD record

template <typename T>
struct WSRing {
    T*   buf      = nullptr;
    int* ready    = nullptr;
    u64  capacity = 0;
    u64  head     = 0;
    u64  tail     = 0;
    __device__ u64 mask() const { return capacity - 1; }

    __device__ bool push(const T& t) {
        u64 idx;
        for (;;) {
            u64 tl = atomicAdd(&tail, 0ull);
            u64 h  = atomicAdd(&head, 0ull);
            if ((tl - h) >= capacity) return false;
            if (atomicCAS(&tail, tl, tl + 1ull) == tl) { idx = tl; break; }
        }
        u64 slot = idx & mask();
        buf[slot] = t;
        __threadfence();
        atomicExch(&ready[slot], 1);
        return true;
    }
    __device__ u64 bulk_claim(uint32_t want, uint32_t* n) {
        for (;;) {
            u64 h = atomicAdd(&head, 0ull);
            u64 t = atomicAdd(&tail, 0ull);
            if (h >= t) { *n = 0; return 0; }
            u64 avail = t - h;
            uint32_t grant = (avail < (u64)want) ? (uint32_t)avail : want;
            if (atomicCAS(&head, h, h + grant) != h) continue;
            *n = grant;
            return h;
        }
    }
    __device__ T read_claimed(u64 idx) {
        u64 slot = idx & mask();
        while (atomicAdd(&ready[slot], 0) == 0) __threadfence();
        __threadfence();
        T v = buf[slot];
        atomicExch(&ready[slot], 0);
        return v;
    }
};

__device__ __forceinline__ void atomicSubU64(u64* p, u64 v) { atomicAdd(p, (u64)0 - v); }

template <uint32_t BS>
__global__ void ws_pipeline_kernel(WSRing<Rec>* rings, int R, u64* g_outstanding, u64* g_sum) {
    const int wid = blockIdx.x;
    WSRing<Rec>* myring = &rings[wid];

    __shared__ uint32_t s_n;
    __shared__ int      s_src;
    __shared__ u64      s_base;
    __shared__ int      s_children;
    __shared__ bool     s_done;
    __shared__ u64      s_red[(BS + 31) / 32];

    const uint32_t cutoff = c_cutoff;
    u64 leaves_per_subtree = 1;
    for (uint32_t d = cutoff; d < DEPTH; d++) leaves_per_subtree *= (u64)c_fanout[d];
    const uint32_t W = c_weight;

    u64 thread_accum = 0;

    for (;;) {
        if (threadIdx.x == 0) {
            uint32_t n = 0;
            u64 base = myring->bulk_claim(BS, &n);
            int src = wid;
            if (n == 0) {
                unsigned int start = (unsigned int)clock64() % (unsigned)R;
                for (int k = 0; k < R; k++) {
                    int v = (int)((start + (unsigned)k) % (unsigned)R);
                    if (v == wid) continue;
                    uint32_t sn = 0;
                    u64 sb = rings[v].bulk_claim((BS + 1) / 2, &sn);
                    if (sn > 0) { base = sb; n = sn; src = v; break; }
                }
            }
            s_n = n; s_base = base; s_src = src; s_children = 0;
            s_done = (n == 0 && atomicAdd(g_outstanding, 0ull) == 0ull);
        }
        __syncthreads();

        if (s_done) break;
        const uint32_t n = s_n;
        if (n == 0) { __nanosleep(64); continue; }

        Rec r; r.level = 0xffffffffu;
        int  my_children = 0;
        bool is_leaf = false;
        if (threadIdx.x < n) {
            r = rings[s_src].read_claimed(s_base + threadIdx.x);
            if (r.level < cutoff) my_children = (int)c_fanout[r.level];
            else                  is_leaf = true;
        }

        if (my_children > 0) atomicAdd(&s_children, my_children);
        __syncthreads();
        if (threadIdx.x == 0 && s_children > 0) atomicAdd(g_outstanding, (u64)s_children);
        __syncthreads();

        if (threadIdx.x < n) {
            if (is_leaf) {
                u64 acc = 0;
                for (u64 i = 0; i < leaves_per_subtree; i++) {
                    u64 t = i + 1;
                    for (uint32_t w = 0; w < W; w++) t = t * LCG_A + LCG_C;
                    asm volatile("" : "+l"(t));
                    acc += 1ull + (t & 0ull);
                    asm volatile("" : "+l"(acc));
                }
                thread_accum += acc;
            } else {
                for (uint32_t i = 0; i < (uint32_t)my_children; i++) {
                    Rec child; child.level = r.level + 1;
                    while (!myring->push(child)) { /* cap >= records: never full */ }
                }
            }
        }
        __threadfence();
        __syncthreads();

        if (threadIdx.x == 0) atomicSubU64(g_outstanding, (u64)n);
        __syncthreads();
    }

    cg::thread_block blk = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(blk);
    u64 v = cg::reduce(warp, thread_accum, cg::plus<u64>());
    if (warp.thread_rank() == 0) s_red[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        constexpr uint32_t NW = (BS + 31) / 32;
        u64 w = (threadIdx.x < NW) ? s_red[threadIdx.x] : 0ull;
        w = cg::reduce(warp, w, cg::plus<u64>());
        if (threadIdx.x == 0) atomicAdd(g_sum, w);
    }
}

__global__ void seed_kernel(WSRing<Rec>* rings, int R, u64* g_out, u64* g_sum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) { rings[i].head = 0; rings[i].tail = 0; }
    if (i == 0) { Rec root{0u}; rings[0].push(root); *g_out = 1ull; *g_sum = 0ull; }
}

// ---- host-side helpers (mirror the runtime adaptive-cutoff decision) --------
using Shape = std::array<uint32_t, DEPTH>;
static u64 records64(const Shape& f, uint32_t cutoff) {
    u64 r = 1; for (uint32_t d = 0; d < cutoff; d++) r *= (u64)f[d]; return r;
}
static u64 leaves_per_rec(const Shape& f, uint32_t cutoff) {
    u64 r = 1; for (uint32_t d = cutoff; d < DEPTH; d++) r *= (u64)f[d]; return r;
}
// largest cutoff in [1, DEPTH-1] with records <= max_records.
static uint32_t adaptive_cutoff(const Shape& f, u64 max_records) {
    uint32_t best = 1;
    for (uint32_t L = 2; L <= DEPTH - 1; L++) {
        if (records64(f, L) <= max_records) best = L; else break;
    }
    return best;
}

struct Run { Shape f; uint32_t W; uint32_t cutoff; };   // cutoff 0 => auto

int main(int argc, char** argv) {
    constexpr uint32_t BS = 256;
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int maxb = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, ws_pipeline_kernel<BS>, BS, 0));
    if (maxb < 1) maxb = 1;
    int R = maxb * prop.multiProcessorCount;
    const u64 MAX_RECORDS = (u64)128 * (u64)R;   // deque-flood cap (validated heuristic)

    std::vector<Run> runs;
    std::vector<u64> vals;
    for (int i = 1; i < argc; i++) vals.push_back(strtoull(argv[i], nullptr, 10));

    if (vals.empty()) {                       // A/B matrix: shapes x {cutoff 1,2,auto}
        Shape shapes[] = {{256,256,256},{1024,1024,1},{100,100,100},{4,4,65536},{64,64,64}};
        for (auto& s : shapes) for (uint32_t cut : {1u, 2u, 0u}) runs.push_back({s, 0u, cut});
    } else if (vals.size() <= 2) {
        uint32_t F = (uint32_t)vals[0]; uint32_t W = vals.size() > 1 ? (uint32_t)vals[1] : 0u;
        runs.push_back({{F, F, F}, W, 0u});
    } else {
        uint32_t W   = vals.size() >= 4 ? (uint32_t)vals[3] : 0u;
        uint32_t cut = vals.size() >= 5 ? (uint32_t)vals[4] : 0u;
        runs.push_back({{(uint32_t)vals[0], (uint32_t)vals[1], (uint32_t)vals[2]}, W, cut});
    }

    // size per-ring capacity to the max used record count across all runs.
    u64 maxrec = 1;
    for (auto& r : runs) {
        uint32_t cut = r.cutoff ? r.cutoff : adaptive_cutoff(r.f, MAX_RECORDS);
        maxrec = std::max(maxrec, records64(r.f, cut));
    }
    u64 cap = 1; while (cap < maxrec) cap <<= 1; if (cap < 1024) cap = 1024;

    WSRing<Rec>* h_rings = (WSRing<Rec>*)malloc(sizeof(WSRing<Rec>) * R);
    for (int i = 0; i < R; i++) {
        h_rings[i] = WSRing<Rec>{}; h_rings[i].capacity = cap;
        CUDA_CHECK(cudaMalloc(&h_rings[i].buf,   sizeof(Rec) * cap));
        CUDA_CHECK(cudaMalloc(&h_rings[i].ready, sizeof(int) * cap));
        CUDA_CHECK(cudaMemset(h_rings[i].ready, 0, sizeof(int) * cap));
    }
    WSRing<Rec>* d_rings; CUDA_CHECK(cudaMalloc(&d_rings, sizeof(WSRing<Rec>) * R));
    CUDA_CHECK(cudaMemcpy(d_rings, h_rings, sizeof(WSRing<Rec>) * R, cudaMemcpyHostToDevice));
    u64 *d_out, *d_sum; CUDA_CHECK(cudaMalloc(&d_out, sizeof(u64))); CUDA_CHECK(cudaMalloc(&d_sum, sizeof(u64)));

    printf("# WS-fused-pipeline prototype: ADAPTIVE-CUTOFF validation\n");
    printf("# GPU=%s SMs=%d blocks/SM=%d R=%d BS=%u MAX_RECORDS=%llu cap/ring=%llu\n",
           prop.name, prop.multiProcessorCount, maxb, R, BS, (u64)MAX_RECORDS, (u64)cap);
    printf("%-14s %-10s %-12s %-12s %-14s %-5s %-10s %-12s\n",
           "shape", "cutoff", "records", "leaves/rec", "result", "ok", "best_ms", "Mleaves/s");

    auto run_once = [&](const Shape& f, uint32_t W, uint32_t cutoff) {
        CUDA_CHECK(cudaMemcpyToSymbol(c_fanout, f.data(), sizeof(uint32_t) * DEPTH));
        CUDA_CHECK(cudaMemcpyToSymbol(c_weight, &W, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_cutoff, &cutoff, sizeof(uint32_t)));
        seed_kernel<<<(R + 255) / 256, 256>>>(d_rings, R, d_out, d_sum);
        ws_pipeline_kernel<BS><<<R, BS>>>(d_rings, R, d_out, d_sum);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    for (auto& r : runs) {
        bool is_auto = (r.cutoff == 0);
        uint32_t cut = is_auto ? adaptive_cutoff(r.f, MAX_RECORDS) : r.cutoff;
        u64 expected = 1; for (uint32_t d = 0; d < DEPTH; d++) expected *= (u64)r.f[d];
        run_once(r.f, r.W, cut);
        u64 got = 0; CUDA_CHECK(cudaMemcpy(&got, d_sum, sizeof(u64), cudaMemcpyDeviceToHost));
        bool ok = (got == expected);
        double best = 1e30;
        for (int i = 0; i < 3; i++) {
            auto t0 = std::chrono::high_resolution_clock::now();
            run_once(r.f, r.W, cut);
            auto t1 = std::chrono::high_resolution_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        char shape[48]; snprintf(shape, sizeof(shape), "%ux%ux%u", r.f[0], r.f[1], r.f[2]);
        char cutlbl[24];
        if (is_auto) snprintf(cutlbl, sizeof(cutlbl), "auto>%u", cut);
        else         snprintf(cutlbl, sizeof(cutlbl), "%u", cut);
        printf("%-14s %-10s %-12llu %-12llu %-14llu %-5s %-10.4f %-12.2f\n",
               shape, cutlbl, records64(r.f, cut), leaves_per_rec(r.f, cut), got,
               ok ? "PASS" : "FAIL", best, (double)expected / (best * 1e3));
        fflush(stdout);
    }
    return 0;
}
