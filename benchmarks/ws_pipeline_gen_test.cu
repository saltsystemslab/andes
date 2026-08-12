// ws_pipeline_gen_test.cu
// G2 (Stage B) standalone verification of the generic WS pipeline kernel codegen
// (include/andes/core/ws_pipeline.cuh), driven by a REAL flow's holder chain
// [fe,fe,fe,transform] + an external reducer — NO executor wiring yet. Confirms
// the monomorphised expand/serial_subtree/run_holder_chain_filtered/commit codegen
// compiles and produces the correct sum (F^3), and reports its register count.
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/task_path.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/core/ws_pipeline.cuh>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <algorithm>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

struct FE { template<class C> __device__ DIMS<1> operator()(C&, uint64_t f) const { return DIMS<1>(f); } };
struct Tr { template<class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t) const { return wrap((uint64_t)1); } };
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

#define CK(call) do{ cudaError_t _e=(call); if(_e!=cudaSuccess){ fprintf(stderr,"CUDA %s @%d: %s\n",#call,__LINE__,cudaGetErrorString(_e)); std::exit(1);} }while(0)

using u64 = unsigned long long;
static constexpr uint32_t BS = 256, DEPTH = 3, Mid0 = 3, Mid1 = 4;

// build the [fe,fe,fe,transform] chain type + instance
static auto make_chain() {
    auto f = flow((Exec*)nullptr).for_each(FE{}).for_each(FE{}).for_each(FE{}).transform(Tr{});
    return HolderChain(f.to_chain());
}
using HC = decltype(make_chain());
using AP = decltype(make_arg_pack((uint64_t)0));
using Reducer = ReducerWrapper<SumU64>;
using VT = typename Reducer::value_type;   // uint64_t (== unsigned long on LP64)

template<size_t CUT>
static double run(HC hc, AP seed, uint64_t F, WSRing<WsRec>* d_rings, int R,
                  u64* d_out, VT* d_accum, uint32_t launch_smem, VT* got) {
    auto once = [&]() {
        CK(cudaMemset(d_accum, 0, sizeof(VT)));
        ws_seed_kernel<<<(R + 255) / 256, 256>>>(d_rings, R, d_out);
        ws_pipeline_kernel<HC, Exec, AP, Reducer, DEPTH, Mid0, Mid1, CUT, BS>
            <<<R, BS, launch_smem>>>(hc, (Exec*)nullptr, seed, d_rings, R, d_out, d_accum, 0u);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    };
    once();
    CK(cudaMemcpy(got, d_accum, sizeof(VT), cudaMemcpyDeviceToHost));
    double best = 1e30;
    for (int i = 0; i < 3; i++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        once();
        auto t1 = std::chrono::high_resolution_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    uint64_t F = argc > 1 ? strtoull(argv[1], nullptr, 10) : 256;
    HC hc = make_chain();
    AP seed = make_arg_pack((uint64_t)F);

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    int maxb = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxb, ws_pipeline_kernel<HC, Exec, AP, Reducer, DEPTH, Mid0, Mid1, 1, BS>, BS, 0));
    if (maxb < 1) maxb = 1;
    int R = maxb * prop.multiProcessorCount;

    uint64_t fanout[3] = {F, F, F};
    // ring cap must hold the peak level==cutoff record count for BOTH cutoffs we test.
    auto records_at = [&](uint32_t cut) { u64 r = 1; for (uint32_t d = 0; d < cut; d++) r *= fanout[d]; return r; };
    u64 maxrec = std::max<u64>(records_at(1), records_at(2));
    u64 cap = 1; while (cap < maxrec) cap <<= 1; if (cap < 1024) cap = 1024;

    WSRing<WsRec>* h = (WSRing<WsRec>*)malloc(sizeof(WSRing<WsRec>) * R);
    for (int i = 0; i < R; i++) {
        h[i] = WSRing<WsRec>{}; h[i].capacity = cap;
        CK(cudaMalloc(&h[i].buf, sizeof(WsRec) * cap));
        CK(cudaMalloc(&h[i].ready, sizeof(int) * cap));
        CK(cudaMemset(h[i].ready, 0, sizeof(int) * cap));
    }
    WSRing<WsRec>* d_rings; CK(cudaMalloc(&d_rings, sizeof(WSRing<WsRec>) * R));
    CK(cudaMemcpy(d_rings, h, sizeof(WSRing<WsRec>) * R, cudaMemcpyHostToDevice));
    u64* d_out; VT* d_accum; CK(cudaMalloc(&d_out, sizeof(u64))); CK(cudaMalloc(&d_accum, sizeof(VT)));

    uint32_t launch_smem = ((((BS + 31) / 32) * (uint32_t)sizeof(u64)) + 15u) / 16u * 16u;

    uint32_t adaptive = ws_adaptive_cutoff(fanout, DEPTH, 1024);
    uint64_t expected = (uint64_t)F * F * F;

    printf("# ws_pipeline_gen_test  GPU=%s SMs=%d blocks/SM=%d R=%d F=%llu expected=%llu adaptive_cutoff=%u\n",
           prop.name, prop.multiProcessorCount, maxb, R, (u64)F, (u64)expected, adaptive);
    printf("%-8s %-16s %-6s %-12s\n", "cutoff", "result", "ok", "best_ms");

    VT got = 0;
    double m1 = run<1>(hc, seed, F, d_rings, R, d_out, d_accum, launch_smem, &got);
    printf("%-8d %-16llu %-6s %-12.4f\n", 1, (u64)got, got == expected ? "PASS" : "FAIL", m1);
    double m2 = run<2>(hc, seed, F, d_rings, R, d_out, d_accum, launch_smem, &got);
    printf("%-8d %-16llu %-6s %-12.4f\n", 2, (u64)got, got == expected ? "PASS" : "FAIL", m2);

    // full host orchestrator: probe fan-out -> adaptive cutoff -> dispatch (the G3 path)
    VT g3 = 1234;
    ws_run_pipeline<Reducer, DEPTH, Mid0, Mid1, BS>(hc, (Exec*)nullptr, seed, d_accum);
    CK(cudaMemcpy(&g3, d_accum, sizeof(VT), cudaMemcpyDeviceToHost));
    printf("orchestrator (ws_run_pipeline)  result=%llu  %s\n",
           (u64)g3, g3 == expected ? "PASS" : "FAIL");

    return 0;
}
