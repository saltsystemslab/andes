// ws_pipeline_gen_test.cu
// G2/redesign standalone verification of the generic WS pipeline codegen
// (ws_pipeline.cuh), driven by a REAL flow's holder chain [fe,fe,fe,transform]
// + an external reducer via the ws_run_pipeline host orchestrator (range-
// coarsened). Confirms the monomorphised subtree/run_holder_chain_filtered/
// commit codegen compiles and produces F^3, and reports register usage.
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

// chain = [fe,fe,fe,transform] (DEPTH=3 for_eachs, transform at index 3); the
// reducer is external. ws_serial_subtree<1,3> runs fe_1,fe_2 then transform[3,4).
static auto make_chain() {
    auto f = flow((Exec*)nullptr).for_each(FE{}).for_each(FE{}).for_each(FE{}).transform(Tr{});
    return HolderChain(f.to_chain());
}
using HC = decltype(make_chain());
using AP = decltype(make_arg_pack((uint64_t)0));
using Reducer = ReducerWrapper<SumU64>;
using VT = typename Reducer::value_type;

int main(int argc, char** argv) {
    uint64_t F = argc > 1 ? strtoull(argv[1], nullptr, 10) : 256;
    HC hc = make_chain();
    AP seed = make_arg_pack((uint64_t)F);
    VT* d = nullptr; CK(cudaMalloc(&d, sizeof(VT)));

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("# ws_pipeline_gen_test  GPU=%s  F=%llu  expected=%llu\n",
           prop.name, (u64)F, (u64)(F * F * F));
    printf("%-16s %-6s %-12s\n", "result", "ok", "best_ms");

    u64 expected = (u64)F * F * F;
    ws_run_pipeline<Reducer, 3, 3, 4>(hc, (Exec*)nullptr, seed, d);
    VT got = 0; CK(cudaMemcpy(&got, d, sizeof(VT), cudaMemcpyDeviceToHost));

    double best = 1e30;
    for (int i = 0; i < 3; i++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        ws_run_pipeline<Reducer, 3, 3, 4>(hc, (Exec*)nullptr, seed, d);
        auto t1 = std::chrono::high_resolution_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    printf("%-16llu %-6s %-12.4f\n", (u64)got, got == expected ? "PASS" : "FAIL", best);
    return 0;
}
