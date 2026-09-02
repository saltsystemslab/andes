// smem<N>() — declare a flow's per-launch dynamic shared-memory size for the
// typed fast-path kernels (a transform/filter chain ending in close). `.smem<0>()`
// launches with ZERO dynamic smem, which recovers full CDP occupancy on Hopper
// (sm_90) for a smem-free flow. Valid only when no functor calls ctx.allocate() /
// ctx.smem_scratch() / ctx.smem_alloc_block() — otherwise the allocator has
// capacity 0 and the call traps (a loud failure, never silent corruption).
//
// See docs/concepts/occupancy.md for the mechanism and the latency-vs-ALU caveat.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

__device__ unsigned long long g_sum = 0;

struct SpawnN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint64_t n) const { return DIMS<1>((uint32_t)n); }
};

// A smem-free body (no ctx.allocate()), so .smem<0>() is safe.
struct AddId {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const {
        uint64_t v = ctx.get_task_id() + 1ULL;
        atomicAdd(&g_sum, v);
        return wrap(v);
    }
};

static __global__ void reset_sum() { g_sum = 0; }

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 1'000'000, 10'000, 1024);

    reset_sum<<<1, 1>>>();
    cudaDeviceSynchronize();

    const uint64_t N = 1000;
    flow(exec)
        .for_each(SpawnN{})
        .transform(AddId{})
        .close()
        .smem<0>()                 // <-- launch the typed close kernel with 0 dynamic smem
        .finalize()
        .submit(N);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long sum = 0;
    cudaMemcpyFromSymbol(&sum, g_sum, sizeof(sum));
    unsigned long long want = N * (N + 1) / 2;   // 1+2+...+N
    std::printf("smem<0>: sum of ids = %llu (expected %llu)\n", sum, want);

    // scoped_runtime owns the executor; no manual free (would double-free).
    return (sum == want) ? 0 : 1;
}
