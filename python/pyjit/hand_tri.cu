// Head-to-head (C++ side): hand-written andes tricount on the SAME graph the
// Python harness wrote. Two versions: `merge` (matches the Python-JIT algorithm
// -> isolates JIT overhead) and `adaptive` (bsearch the shorter suffix, the
// benchmark's optimization -> shows the tuning gap). Times launch_tasks only.
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

static std::vector<long long> rd(const char* fn) {
    FILE* f = fopen(fn, "rb");
    long long n = 0; size_t got = fread(&n, sizeof(long long), 1, f); (void)got;
    std::vector<long long> v(n);
    got = fread(v.data(), sizeof(long long), n, f);
    fclose(f);
    return v;
}

struct Spawn {
    int n;
    template<class C> __device__ DIMS<1> operator()(C&, int) const { return DIMS<1>((uint32_t)n); }
};

// merge intersection — identical algorithm to the Python-JIT kernel
struct Merge {
    const long long *off, *nbr, *es, *ed;
    template<class C> __device__ CudaTuple<long long> operator()(C& ctx, int) const {
        long long e = (long long)ctx.get_coords()[0];
        long long u = es[e], v = ed[e];
        long long i = off[u];
        while (i < off[u + 1] && nbr[i] <= v) i++;
        long long count = 0, j = off[v];
        while (i < off[u + 1] && j < off[v + 1]) {
            long long a = nbr[i], b = nbr[j];
            if (a == b) { count++; i++; j++; }
            else if (a < b) i++;
            else j++;
        }
        return wrap(count);
    }
};

// adaptive — bsearch the shorter >v suffix into the longer (the benchmark's opt)
struct Adaptive {
    const long long *off, *nbr, *es, *ed;
    __device__ static bool present(const long long* a, long long lo, long long hi, long long key) {
        while (lo < hi) { long long m = lo + ((hi - lo) >> 1); long long val = a[m];
            if (val < key) lo = m + 1; else if (val > key) hi = m; else return true; }
        return false;
    }
    template<class C> __device__ CudaTuple<long long> operator()(C& ctx, int) const {
        long long e = (long long)ctx.get_coords()[0];
        long long u = es[e], v = ed[e];
        long long i = off[u]; while (i < off[u + 1] && nbr[i] <= v) i++;
        long long us = i, ue = off[u + 1], vs = off[v], ve = off[v + 1];
        long long lu = ue - us, lv = ve - vs, count = 0;
        if (lu == 0 || lv == 0) return wrap(0ll);
        if ((long long)min(lu, lv) * 8 < lu + lv) {           // lopsided -> bsearch
            if (lu <= lv) for (long long k = us; k < ue; k++) count += present(nbr, vs, ve, nbr[k]);
            else          for (long long k = vs; k < ve; k++) count += present(nbr, us, ue, nbr[k]);
        } else {                                              // balanced -> merge
            long long a2 = us, b2 = vs;
            while (a2 < ue && b2 < ve) { long long a = nbr[a2], b = nbr[b2];
                count += (a == b); a2 += (a <= b); b2 += (a >= b); }
        }
        return wrap(count);
    }
};

struct Sum {
    __host__ __device__ static long long identity() { return 0; }
    __device__ static long long combine(long long a, long long b) { return a + b; }
    __device__ static void commit(long long* acc, long long v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

template<typename Body>
static void run(const char* name, Exec* e, Body body, int n_edges) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    // warmup
    { auto f = flow(e).for_each(Spawn{n_edges}).transform(body).reduce(ReducerWrapper<struct Sum>{}).finalize_with_result();
      auto h = f.submit(0); e->launch_tasks(); cudaDeviceSynchronize(); (void)h.get(); }
    double best = 1e18; long long res = 0;
    for (int it = 0; it < 5; it++) {
        auto f = flow(e).for_each(Spawn{n_edges}).transform(body).reduce(ReducerWrapper<struct Sum>{}).finalize_with_result();
        cudaEventRecord(a);
        auto h = f.submit(0); e->launch_tasks();
        cudaEventRecord(b); cudaEventSynchronize(b);
        res = h.get();
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        if (ms < best) best = ms;
    }
    printf("HAND %-8s tricount        : %lld triangles   %.2f ms\n", name, res, best);
}

int main() {
    auto off = rd("/tmp/g_off.bin"), nbr = rd("/tmp/g_nbr.bin");
    auto es = rd("/tmp/g_es.bin"), ed = rd("/tmp/g_ed.bin");
    int n_edges = (int)es.size();
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();

    auto up = [](const std::vector<long long>& v) {
        long long* d; cudaMalloc(&d, v.size() * sizeof(long long));
        cudaMemcpy(d, v.data(), v.size() * sizeof(long long), cudaMemcpyHostToDevice); return d; };
    long long *doff = up(off), *dnbr = up(nbr), *des = up(es), *ded = up(ed);

    run("merge", e, Merge{doff, dnbr, des, ded}, n_edges);
    run("adaptive", e, Adaptive{doff, dnbr, des, ded}, n_edges);
    return 0;
}
