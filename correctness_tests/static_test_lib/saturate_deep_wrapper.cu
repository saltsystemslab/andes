// Deep / skewed recurse -> reduce under .saturate<W>() / .saturate() with the
// opt-in reduce-fold depth cap. The reduce fold recurses on the device stack (a
// frame per level); ANDES_FOLD_MAX_DEPTH spawns a real task every 64 inline
// levels, so a 100k-deep chain folds without overflowing the stack. Own TU
// because the cap is a compile-time setting.
#define ANDES_FOLD_MAX_DEPTH 64
#include "saturate_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

using namespace andes;
using SdExecutor = andes::Executor<andes::GpuTaskBase*>;

__device__ unsigned long long sd_nodes = 0, sd_folded = 0;

static SdExecutor* sd_make_executor() {
    static bool init = false;
    if (!init) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        init = true;
    }
    return SdExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024);
}
static void sd_reset() {
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(sd_nodes, &z, sizeof(z));
    cudaMemcpyToSymbol(sd_folded, &z, sizeof(z));
    cudaDeviceSynchronize();
}
template<typename Ctx>
__device__ void sd_note() {
    atomicAdd(&sd_nodes, 1ull);
    if constexpr (andes::is_fold_ctx_v<Ctx>) atomicAdd(&sd_folded, 1ull);
}

struct SdChain {   // n+1 nodes, each contributes 1
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t n) const {
        sd_note<Ctx>();
        if (n > 0) ctx.subtask(SdChain{}, n - 1);
        return 1ull;
    }
};
struct SdCaterpillar {   // spine of depth n with a leaf off every spine node: 2n+1 nodes
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t n, uint32_t leaf) const {
        sd_note<Ctx>();
        if (leaf || n == 0) return 1ull;
        ctx.subtask(SdCaterpillar{}, 0u, 1u);
        ctx.subtask(SdCaterpillar{}, n - 1, 0u);
        return 1ull;
    }
};

template<uint32_t W, typename Flow>
static auto sd_saturate(Flow f) {
    if constexpr (W == 0xFFFFFFFFu) return f.saturate();
    else return f.template saturate<W>();
}

template<uint32_t W, typename Body, typename... Args>
static int sd_case(const char* name, unsigned long long nodes, bool expect_fold, Args... args) {
    auto* ex = sd_make_executor();
    if (!ex) return TEST_FAILURE;
    sd_reset();
    auto h = sd_saturate<W>(flow(ex).recurse(Body{})).reduce(sum_reducer<uint64_t>())
                 .finalize_with_result().submit(args...);
    ex->launch_tasks();
    const uint64_t v = h.get();
    cudaError_t e = cudaDeviceSynchronize();
    unsigned long long n = 0, fo = 0;
    cudaMemcpyFromSymbol(&n, sd_nodes, sizeof(n));
    cudaMemcpyFromSymbol(&fo, sd_folded, sizeof(fo));
    SdExecutor::free_on_device(ex);
    const bool ok = e == cudaSuccess && v == nodes && n == nodes && (!expect_fold || fo > 0);
    printf("[%s] sum=%llu nodes=%llu/%llu folded=%llu %s\n", name, (unsigned long long)v, n, nodes, fo,
           ok ? "OK" : "FAIL");
    return ok ? TEST_SUCCESS : TEST_FAILURE;
}

int test_saturate_deep_reduce() {
    int rc = sd_case<1, SdChain>("deep reduce chain w1", 100001ull, true, (uint32_t)100000);
    rc |= sd_case<1, SdCaterpillar>("deep reduce caterpillar w1", 40001ull, true, (uint32_t)20000, 0u);
    rc |= sd_case<2, SdCaterpillar>("deep reduce caterpillar w2", 40001ull, true, (uint32_t)20000, 0u);
    // The auto knee needs a GPU-wide frontier that these never reach: they
    // spawn (a round per level), so fewer levels.
    rc |= sd_case<0xFFFFFFFFu, SdChain>("deep reduce chain auto", 2001ull, false, (uint32_t)2000);
    rc |= sd_case<0xFFFFFFFFu, SdCaterpillar>("deep reduce caterpillar auto", 2001ull, false, (uint32_t)1000, 0u);
    return rc;
}
