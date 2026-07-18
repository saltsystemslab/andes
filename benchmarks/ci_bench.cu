/**
 * @file ci_bench.cu
 * @brief Nightly CI benchmark driver — emits CSV for the README result figures.
 *
 * Produces three CSVs under <outdir> (default "bench"):
 *   per_op.csv   op,n,melems_per_s      — throughput of a representative
 *                                          pipeline exercising each operator.
 *   scaling.csv  n,time_ms,geps         — for_each->transform->reduce wall time
 *                                          + throughput (billion elems/s) vs N.
 *   spawn.csv    fanout,mtasks_per_s    — device-side task spawn rate vs the
 *                                          for_each fan-out (enqueue-bound).
 *
 * Sizing mirrors spawn_throughput_bench (proven). Kept conservative so it fits
 * the CI node (d4067) and finishes quickly. Build under -DANDES_BENCHMARKS=ON.
 *   Run: ./benchmarks/ci_bench [outdir]
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                        \
    do { cudaError_t _e = (call);                                               \
         if (_e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                     __LINE__, cudaGetErrorString(_e)); std::exit(1); }         \
    } while (0)

// ── functors (payload = (int* counter, int n); n also carries the fan-out) ──
struct SpawnN { template <class C> __device__ DIMS<1> operator()(C&, int* c, int n) const { return DIMS<1>(n); } };
struct Bump   { template <class C> __device__ CudaTuple<int*, int> operator()(C&, int* c, int n) const { atomicAdd(c, 1); return wrap(c, n); } };
struct OneU64 { template <class C> __device__ CudaTuple<uint64_t> operator()(C&, int* c, int n) const { return wrap((uint64_t)1); } };
// These follow OneU64, so their input is the uint64_t it produces.
struct KeepAll{ template <class C> __device__ bool operator()(C&, uint64_t x) const { return true; } };
struct CollectU64 { template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const { return wrap(x); } };
struct VecSize { template <class C, class V> __device__ CudaTuple<uint64_t> operator()(C&, V* v) const { return wrap((uint64_t)v->size()); } };
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

static Exec* build_exec(long long N) {
    // Mirror spawn_throughput_bench: one for_each(DIMS<1>(N)) task holds N
    // threads (bucket next_pow2_bit(N)); size queues + pool for a few live
    // stages of N single-thread continuations.
    uint32_t tasks_per_queue = (uint32_t)N + 1024u;
    uint64_t slots_per_block = 1024;
    uint64_t pool_blocks     = ((uint64_t)N * 4 + slots_per_block - 1) / slots_per_block;
    return Exec::builder()
        .max_threads_per_task(1u << 31)
        .tasks_per_queue(tasks_per_queue)
        .pool_blocks(pool_blocks)
        .slots_per_block(slots_per_block)
        .build();
}

// Time a finalized flow (best of `iters`), returning best wall-ms.
template <class FinT>
static double best_ms(FinT& fin, Exec* e, int* d_cnt, int N, int iters) {
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
    fin.submit(d_cnt, N); e->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());  // warm-up
    double best = 1e30;
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
        auto t0 = std::chrono::high_resolution_clock::now();
        fin.submit(d_cnt, N); e->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best) best = ms;
    }
    return best;
}

int main(int argc, char** argv) {
    std::string outdir = (argc > 1) ? argv[1] : "bench";
    const int ITERS = 3;
    andes::scoped_runtime rt(16ULL << 30);
    int* d_cnt = nullptr; CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));

    // ONE executor, sized for the largest N used below, reused across every
    // section. scoped_runtime auto-registers it and frees it at scope exit, so
    // we must NOT call Exec::free_on_device() ourselves — doing so double-frees
    // (the manual free + ~scoped_runtime's free), which segfaults in
    // move_to_host at teardown. build_exec's tasks_per_queue(~N) over-provisions
    // for smaller N, which is fine.
    Exec* e = build_exec(10'000'000LL);

    // ── 1. per-operator throughput (fixed N; each row = a representative
    //       pipeline that exercises the named op) ────────────────────────────
    {
        FILE* f = fopen((outdir + "/per_op.csv").c_str(), "w");
        fprintf(f, "op,n,melems_per_s\n");
        const int N = 2'000'000;
        auto row = [&](const char* op, double ms) {
            fprintf(f, "%s,%d,%.2f\n", op, N, (double)N / (ms * 1e3));
        };
        { auto fin = flow(e).for_each(SpawnN{}).transform(Bump{}).transform(OneU64{})
                            .reduce(ReducerWrapper<SumU64>{}).finalize();
          row("transform", best_ms(fin, e, d_cnt, N, ITERS)); }
        { auto fin = flow(e).for_each(SpawnN{}).transform(OneU64{}).filter(KeepAll{})
                            .reduce(ReducerWrapper<SumU64>{}).finalize();
          row("filter", best_ms(fin, e, d_cnt, N, ITERS)); }
        { auto fin = flow(e).for_each(SpawnN{}).transform(OneU64{})
                            .reduce(ReducerWrapper<SumU64>{}).finalize();
          row("reduce", best_ms(fin, e, d_cnt, N, ITERS)); }
        { auto fin = flow(e).for_each(SpawnN{}).transform(OneU64{})
                            .aggregate(CollectU64{}).transform(VecSize{}).finalize();
          row("aggregate", best_ms(fin, e, d_cnt, N, ITERS)); }
        fclose(f);
        printf("[ci_bench] wrote %s/per_op.csv\n", outdir.c_str());
    }

    // ── 2. throughput scaling: for_each->transform->reduce vs N ─────────────
    {
        FILE* f = fopen((outdir + "/scaling.csv").c_str(), "w");
        fprintf(f, "n,time_ms,geps\n");
        // Capped so tasks_per_queue (~N) + pool fit the CI node's 48 GB; the
        // fan-out materializes N child tasks, so memory scales with N.
        const long long Ns[] = {1'000'000LL, 2'500'000LL, 5'000'000LL, 10'000'000LL};
        for (long long N : Ns) {
            auto fin = flow(e).for_each(SpawnN{}).transform(OneU64{})
                              .reduce(ReducerWrapper<SumU64>{}).finalize();
            double ms = best_ms(fin, e, d_cnt, (int)N, ITERS);
            fprintf(f, "%lld,%.3f,%.4f\n", N, ms, (double)N / (ms * 1e6));
        }
        fclose(f);
        printf("[ci_bench] wrote %s/scaling.csv\n", outdir.c_str());
    }

    // ── 3. spawn throughput vs fan-out (enqueue-bound fanout shape) ─────────
    {
        FILE* f = fopen((outdir + "/spawn.csv").c_str(), "w");
        fprintf(f, "fanout,mtasks_per_s\n");
        const long long Fs[] = {250'000LL, 1'000'000LL, 2'500'000LL, 10'000'000LL};
        for (long long F : Fs) {
            auto fin = flow(e).for_each(SpawnN{}).transform(Bump{}).finalize();
            double ms = best_ms(fin, e, d_cnt, (int)F, ITERS);
            fprintf(f, "%lld,%.2f\n", F, (double)F / (ms * 1e3));
        }
        fclose(f);
        printf("[ci_bench] wrote %s/spawn.csv\n", outdir.c_str());
    }

    CUDA_CHECK(cudaFree(d_cnt));
    printf("[ci_bench] done\n");
    return 0;
}
