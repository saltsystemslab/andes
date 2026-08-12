// ws_g4_taskspan.cu
// G4 measurement: a faithful port of the artifact's task_span_scalability flow
// (for_each(SpawnN) -> transform(Collatz) -> reduce(sum), single for_each) so we
// can A/B the WS-fused path vs the bulk-sync executor on ONE binary via the
// ANDES_NO_WS kill-switch. Collatz is a real coordinate-dependent transform, so
// the reduced result is identical WS vs bulk-sync (correctness cross-check).
//
// NOTE: this is a DEPTH=1 (single for_each) shape. The WS pipeline coarsens by
// making intermediate for_each levels serial, which needs DEPTH>=2; at DEPTH=1
// every leaf becomes a ring record (block-0 expansion), so this measures the
// small-n dispatch-bound regime where WS still wins, and shows the single-level
// scale limitation (range-coarsening is the follow-up). The multi-level headline
// win (415x) is measured separately by ws_pipeline_baseline.
//
// Run:  ./ws_g4_taskspan            # WS-fused (auto-routed)
//       ANDES_NO_WS=1 ./ws_g4_taskspan   # bulk-sync executor
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CK(call) do{ cudaError_t _e=(call); if(_e!=cudaSuccess){ fprintf(stderr,"CUDA %s @%d: %s\n",#call,__LINE__,cudaGetErrorString(_e)); std::exit(1);} }while(0)

struct SpawnN  { template<class C> __device__ DIMS<1> operator()(C&, uint64_t n) const { return DIMS<1>(n); } };
// Collatz: real coordinate-dependent transform (# steps to reach 1 for coord+1).
struct CollatzTask {
    template<class C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint64_t) const {
        uint64_t x = ctx.get_task_id() + 1;
        uint64_t steps = 0;
        while (x != 1 && steps < 1000) { x = (x & 1ull) ? (3 * x + 1) : (x >> 1); steps++; }
        return wrap(steps);
    }
};
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

int main(int argc, char** argv) {
    const bool ws = (getenv("ANDES_NO_WS") == nullptr);
    andes::scoped_runtime rt(16ULL << 30);
    // sized for the largest n below (single for_each -> n tasks)
    Exec* e = Exec::builder().max_threads_per_task(1u << 31)
                             .tasks_per_queue(200000u).pool_blocks(4096).slots_per_block(1024).build();

    auto fin = flow(e).for_each(SpawnN{}).transform(CollatzTask{})
                      .reduce(ReducerWrapper<SumU64>{}).finalize_with_result();

    printf("# ws_g4_taskspan  path=%s  (for_each(n)->transform(Collatz)->reduce(sum))\n",
           ws ? "WS-FUSED" : "BULK-SYNC");
    printf("%-10s %-18s %-12s\n", "n", "result", "best_ms");
    for (uint64_t n : {1000ull, 10000ull, 100000ull, 1000000ull, 10000000ull}) {
        auto h = fin.submit(n);
        e->launch_tasks();          // WS path: ~noop; bulk-sync path: runs the executor
        uint64_t got = h.get();
        double best = 1e30;
        for (int i = 0; i < 3; i++) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto hh = fin.submit(n); e->launch_tasks(); (void)hh.get();
            auto t1 = std::chrono::high_resolution_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        printf("%-10llu %-18llu %-12.4f\n", (unsigned long long)n, (unsigned long long)got, best);
        fflush(stdout);
    }
    return 0;
}
