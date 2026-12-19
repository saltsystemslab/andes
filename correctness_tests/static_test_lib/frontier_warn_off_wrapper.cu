// ANDES_FRONTIER_GROW_WARN=0: a frontier that outgrows its capacity prints no
// warning. Its own test binary (the setting is compile-time and process-wide).
#define ANDES_FRONTIER_GROW_WARN 0
#include "frontier_overflow_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;
using FwExecutor = Executor<GpuTaskBase*, 256>;
__device__ unsigned long long fw_nodes = 0;
struct FwCap { template<typename... A> __device__ uint32_t operator()(A...) const { return 10u; } };
struct FwTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&fw_nodes, 1ull);
        if (depth > 0) { ctx.spawn(depth - 1); ctx.spawn(depth - 1); }
        ctx.kill_task();
        return wrap();
    }
};
int test_frontier_grow_warning_off() {
    andes_test_init_global_allocator(4ULL * 1024 * 1024 * 1024, 42);
    auto* ex = FwExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024);
    const unsigned long long w0 = frontier_grow_warnings();
    auto f = flow(ex).frontier(FwTree{}, FwCap{}).finalize();
    f.submit((uint32_t)16);
    ex->launch_tasks();
    unsigned long long n = 0;
    cudaMemcpyFromSymbol(&n, fw_nodes, 8);
    const unsigned long long w = frontier_grow_warnings() - w0;
    printf("[grow warning off] nodes=%llu (want %u) warnings=%llu (want 0)\n", n, (1u << 17) - 1u, w);
    FwExecutor::free_on_device(ex);
    return (w == 0 && n == (1u << 17) - 1u) ? FO_SUCCESS : FO_FAILURE;
}
