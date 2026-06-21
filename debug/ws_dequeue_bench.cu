// Microbench: which wide-for_each DEQUEUE mechanic is faster in practice?
//
// Models the WS executor's choice for draining a wide task = a logical range
// [0,N) with a shared chunk cursor, claimed piecemeal by a persistent grid of
// worker blocks (one block = one worker, ExecutorBlockSize threads). Two variants:
//
//  A) PEEK-HEAD: the ranged entry sits at a per-SM ring head; a worker peeks it
//     (head NOT advanced), atomicAdd's a chunk off its cursor, runs the chunk
//     across its 256 threads, leaves the entry. Head advances past it only when a
//     claimer sees the cursor exhausted (CAS). Many workers hammer one head slot.
//
//  B) RECIRCULATE: the ranged entry is a normal ring element; a worker claims it
//     (head advances, MPMC-as-today), atomicAdd's ONE chunk, and if more remains
//     re-pushes the desc to the tail BEFORE running its chunk, so it stays
//     continuously claimable. Ring head stays monotonic; the desc bounces.
//
// Both drive the SAME shared cursor (next_chunk) + completion (ran) + retire-once
// semantics, so they do identical total work; only the ring discipline differs.
// We time the full drain and report per-block chunk counts (load balance).
//
// Workloads: UNIFORM (every logical_tid costs the same) and SKEWED (a sparse set
// of logical_tids cost heavy_mult x more) — skew is where load-balancing matters.
//
// Build: nvcc -O3 -arch=sm_90 -std=c++17 ws_dequeue_bench.cu -o bench
//   -DVARIANT_A (peek-head) or -DVARIANT_B (recirculate). Default B.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <chrono>

#ifndef WS_BLOCK
#define WS_BLOCK 256
#endif
#ifndef CHUNK
#define CHUNK 1024
#endif
#if !defined(VARIANT_A) && !defined(VARIANT_B)
#define VARIANT_B 1
#endif

// One wide ranged task. next_chunk = claim cursor over [0,n); ran = completion.
struct WideDesc {
    unsigned long long n;
    unsigned long long next_chunk;
    unsigned long long ran;
};

// Per-SM ring of tagged desc-index entries. Element = int32 desc index, or -1 empty.
// head/tail are claim cursors. For the bench we have a single global ring set
// (sharded) seeded with the wide descs; that's enough to compare the two
// disciplines under contention.
struct Ring {
    int*               buf;     // [cap] desc indices (-1 = consumed)
    int*               ready;   // [cap] publish flags
    unsigned long long cap;
    unsigned long long head;
    unsigned long long tail;
};

// Per-logical-tid synthetic work; returns a value summed into `out` so nothing is
// optimized away and we can verify correctness (== expected sum).
__device__ __forceinline__ unsigned long long
do_work(unsigned long long lt, int heavy_stride, uint32_t light, uint32_t heavy_mult) {
    uint64_t iters = (heavy_stride > 0 && (lt % heavy_stride) == 0)
                         ? (uint64_t)light * heavy_mult : (uint64_t)light;
    uint64_t acc = lt + 1;
    for (uint64_t k = 0; k < iters; ++k)
        acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
    // contribute 1 per logical_tid (so the sum == N), but keep acc live.
    return 1ull + (acc == 0xFFFFFFFFFFFFFFFFULL ? 1ull : 0ull);
}

// Run a claimed chunk [base, base+g) across the block's WS_BLOCK threads.
__device__ __forceinline__ void run_chunk(WideDesc* d, unsigned long long base,
                                           unsigned long long g, unsigned long long* out,
                                           int heavy_stride, uint32_t light, uint32_t heavy_mult,
                                           unsigned long long* block_chunks) {
    for (unsigned long long o = threadIdx.x; o < g; o += WS_BLOCK) {
        unsigned long long lt = base + o;
        unsigned long long v = do_work(lt, heavy_stride, light, heavy_mult);
        atomicAdd(out, v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd((unsigned long long*)&d->ran, g);
        atomicAdd(block_chunks + blockIdx.x, 1ull);  // load-balance instrumentation
    }
    __syncthreads();
}

#ifdef VARIANT_A
// PEEK-HEAD: ranged entry stays at the ring head, peeked until exhausted.
__global__ void drain_peek(Ring* rings, int n_rings, WideDesc* descs,
                           unsigned long long* out, int heavy_stride, uint32_t light,
                           uint32_t heavy_mult, unsigned long long* block_chunks,
                           unsigned long long total_n) {
    __shared__ unsigned long long s_base, s_g;
    __shared__ int s_state;     // 0 empty/spin, 1 chunk
    __shared__ int s_desc;
    const int shard = blockIdx.x % n_rings;
    for (;;) {
        if (threadIdx.x == 0) {
            s_state = 0;
            // PEEK: find a ring whose head holds a ranged entry; claim a chunk,
            // LEAVE the head in place. Head advances only when the cursor is
            // observed exhausted (one CAS winner consumes the slot).
            for (int i = 0; i < n_rings; ++i) {
                Ring* r = &rings[(shard + i) % n_rings];
                unsigned long long h = atomicAdd((unsigned long long*)&r->head, 0ull);
                unsigned long long t = atomicAdd((unsigned long long*)&r->tail, 0ull);
                if (h >= t) continue;
                int di = r->buf[h & (r->cap - 1)];
                if (di < 0) { atomicCAS((unsigned long long*)&r->head, h, h + 1); break; }
                WideDesc* d = &descs[di];
                unsigned long long base = atomicAdd((unsigned long long*)&d->next_chunk, (unsigned long long)CHUNK);
                if (base >= d->n) {
                    atomicCAS((unsigned long long*)&r->head, h, h + 1);  // exhausted -> consume
                } else {
                    s_desc = di; s_base = base;
                    s_g = (CHUNK < d->n - base) ? CHUNK : (d->n - base);
                    s_state = 1;
                }
                break;
            }
        }
        __syncthreads();
        if (s_state == 1) {
            run_chunk(&descs[s_desc], s_base, s_g, out, heavy_stride, light, heavy_mult, block_chunks);
        } else {
            __shared__ int s_done;
            if (threadIdx.x == 0) s_done = (atomicAdd(out, 0ull) >= total_n) ? 1 : 0;
            __syncthreads();
            if (s_done) break;
            __nanosleep(64);
        }
        __syncthreads();
    }
}
#endif

#ifdef VARIANT_B
// RECIRCULATE: claim entry (head advances), re-push to tail if more remains, run chunk.
__device__ __forceinline__ void ring_push(Ring* r, int di) {
    unsigned long long idx = atomicAdd((unsigned long long*)&r->tail, 1ull);
    unsigned long long slot = idx & (r->cap - 1);
    r->buf[slot] = di;
    __threadfence();
    atomicExch(&r->ready[slot], 1);
}
__device__ __forceinline__ int ring_claim(Ring* r) {
    for (;;) {
        unsigned long long h = atomicAdd((unsigned long long*)&r->head, 0ull);
        unsigned long long t = atomicAdd((unsigned long long*)&r->tail, 0ull);
        if (h >= t) return -2;  // empty
        if (atomicCAS((unsigned long long*)&r->head, h, h + 1) != h) continue;
        unsigned long long slot = h & (r->cap - 1);
        while (atomicAdd(&r->ready[slot], 0) == 0) __threadfence();
        __threadfence();
        int di = r->buf[slot];
        atomicExch(&r->ready[slot], 0);
        return di;
    }
}
__global__ void drain_recirc(Ring* rings, int n_rings, WideDesc* descs,
                             unsigned long long* out, int heavy_stride, uint32_t light,
                             uint32_t heavy_mult, unsigned long long* block_chunks,
                             unsigned long long total_n) {
    __shared__ unsigned long long s_base, s_g;
    __shared__ int s_state, s_desc;
    const int shard = blockIdx.x % n_rings;
    for (;;) {
        if (threadIdx.x == 0) {
            s_state = 2; s_desc = -1;
            for (int i = 0; i < n_rings; ++i) {
                Ring* r = &rings[(shard + i) % n_rings];
                int di = ring_claim(r);
                if (di == -2) continue;          // empty
                WideDesc* d = &descs[di];
                unsigned long long base = atomicAdd((unsigned long long*)&d->next_chunk, (unsigned long long)CHUNK);
                if (base >= d->n) { s_state = 0; break; }  // exhausted: drop (don't re-push)
                // re-push BEFORE running so it stays claimable while we work
                if (base + CHUNK < d->n) ring_push(&rings[shard], di);
                s_desc = di; s_base = base;
                s_g = (CHUNK < d->n - base) ? CHUNK : (d->n - base);
                s_state = 1; break;
            }
        }
        __syncthreads();
        int st = s_state;
        if (st == 1) run_chunk(&descs[s_desc], s_base, s_g, out, heavy_stride, light, heavy_mult, block_chunks);
        else {
            __shared__ int s_done;
            if (threadIdx.x == 0) {
                // done when all logical work has run
                s_done = (atomicAdd(out, 0ull) >= total_n) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) break;
            __nanosleep(64);
        }
        __syncthreads();
    }
}
#endif

static int probe_sms() {
    int dev = 0; cudaGetDevice(&dev);
    int sm = 0; cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm;
}

// Seed: one wide desc of size N, with `seed_copies` references spread across rings.
// For PEEK-HEAD seed_copies == n_rings (one head per ring to peek). For RECIRC,
// seed a handful so the grid picks up fast and recirculation spreads them.
struct BenchResult { double ms; unsigned long long sum; unsigned long long max_block; unsigned long long min_block; };

static BenchResult run_bench(const char* label, unsigned long long N, int heavy_stride,
                             uint32_t light, uint32_t heavy_mult, int n_rings,
                             int resident_blocks, int seed_copies) {
    // rings
    Ring* h_rings = (Ring*)malloc(sizeof(Ring) * n_rings);
    const unsigned long long cap = 1u << 16;
    for (int i = 0; i < n_rings; ++i) {
        cudaMalloc(&h_rings[i].buf, sizeof(int) * cap);
        cudaMalloc(&h_rings[i].ready, sizeof(int) * cap);
        cudaMemset(h_rings[i].buf, 0xFF, sizeof(int) * cap);   // -1
        cudaMemset(h_rings[i].ready, 0, sizeof(int) * cap);
        h_rings[i].cap = cap; h_rings[i].head = 0; h_rings[i].tail = 0;
    }
    // one wide desc
    WideDesc h_desc{N, 0, 0};
    WideDesc* d_descs; cudaMalloc(&d_descs, sizeof(WideDesc));
    cudaMemcpy(d_descs, &h_desc, sizeof(WideDesc), cudaMemcpyHostToDevice);

    // seed copies (index 0) into rings round-robin, set ready=1, tail++
    for (int c = 0; c < seed_copies; ++c) {
        int ri = c % n_rings;
        int zero = 0; int one = 1;
        cudaMemcpy(&h_rings[ri].buf[h_rings[ri].tail], &zero, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(&h_rings[ri].ready[h_rings[ri].tail], &one, sizeof(int), cudaMemcpyHostToDevice);
        h_rings[ri].tail++;
    }
    Ring* d_rings; cudaMalloc(&d_rings, sizeof(Ring) * n_rings);
    cudaMemcpy(d_rings, h_rings, sizeof(Ring) * n_rings, cudaMemcpyHostToDevice);

    unsigned long long* d_out; cudaMalloc(&d_out, sizeof(unsigned long long));
    cudaMemset(d_out, 0, sizeof(unsigned long long));
    unsigned long long* d_bc; cudaMalloc(&d_bc, sizeof(unsigned long long) * resident_blocks);
    cudaMemset(d_bc, 0, sizeof(unsigned long long) * resident_blocks);

    cudaDeviceSynchronize();
    auto t0 = std::chrono::high_resolution_clock::now();
#ifdef VARIANT_A
    drain_peek<<<resident_blocks, WS_BLOCK>>>(d_rings, n_rings, d_descs, d_out, heavy_stride, light, heavy_mult, d_bc, N);
#else
    drain_recirc<<<resident_blocks, WS_BLOCK>>>(d_rings, n_rings, d_descs, d_out, heavy_stride, light, heavy_mult, d_bc, N);
#endif
    cudaError_t e = cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    unsigned long long sum = 0; cudaMemcpy(&sum, d_out, sizeof(sum), cudaMemcpyDeviceToHost);
    unsigned long long* h_bc = (unsigned long long*)malloc(sizeof(unsigned long long) * resident_blocks);
    cudaMemcpy(h_bc, d_bc, sizeof(unsigned long long) * resident_blocks, cudaMemcpyDeviceToHost);
    unsigned long long mx = 0, mn = ~0ull;
    for (int i = 0; i < resident_blocks; ++i) { if (h_bc[i] > mx) mx = h_bc[i]; if (h_bc[i] < mn) mn = h_bc[i]; }

    const char* err = (e == cudaSuccess) ? "ok" : cudaGetErrorString(e);
    printf("  %-14s N=%-10llu stride=%-6d -> %8.2f ms  sum=%llu(%s) chunks/block[min=%llu max=%llu] %s\n",
           label, N, heavy_stride, ms, sum, (sum == N ? "OK" : "BAD"),
           mn, mx, err);

    for (int i = 0; i < n_rings; ++i) { cudaFree(h_rings[i].buf); cudaFree(h_rings[i].ready); }
    cudaFree(d_rings); cudaFree(d_descs); cudaFree(d_out); cudaFree(d_bc);
    free(h_rings); free(h_bc);
    BenchResult r{ms, sum, mx, mn};
    return r;
}

int main() {
#ifdef VARIANT_A
    printf("=== ws_dequeue_bench [VARIANT A: PEEK-HEAD] CHUNK=%d ===\n", CHUNK);
#else
    printf("=== ws_dequeue_bench [VARIANT B: RECIRCULATE] CHUNK=%d ===\n", CHUNK);
#endif
    int sms = probe_sms();
    int resident = 2 * sms;
    int n_rings = sms;            // one ring per SM
    int seed = n_rings;           // peek: one head per ring; recirc: spreads fast
    printf("    SMs=%d resident_blocks=%d rings=%d\n", sms, resident, n_rings);

    // warmup
    run_bench("warmup", 1u << 20, 0, 200, 1, n_rings, resident, seed);

    // UNIFORM: pure throughput. light work per element.
    run_bench("uniform-1M",  1u << 20, 0, 200, 1, n_rings, resident, seed);
    run_bench("uniform-10M", 10000000ull, 0, 200, 1, n_rings, resident, seed);

    // SKEWED: sparse heavy elements -> load balancing matters.
    run_bench("skew-10M",    10000000ull, 9973, 200, 2000, n_rings, resident, seed);
    run_bench("skew-1M",     1u << 20,     997,  200, 500,  n_rings, resident, seed);

    printf("=== done ===\n");
    return 0;
}
