// frontier() — double-buffered, on-GPU frontier expansion for recursive fan-out
// (BFS/SSSP/tree walks). Each round processes the current buffer and writes
// children into the next via ctx.spawn() (or ctx.reserve()/ctx.write() for
// batches); a controller kernel swaps buffers and relaunches with no executor
// round-trip and no per-task allocation.
//
// A frontier is a side-effecting terminal — read results via a side channel (a
// __device__ counter here), not a future. To return a value, follow the frontier
// with .close()/.reduce()/.filter(). Based on the frontier correctness suite.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

__device__ unsigned long long g_visited = 0;

// Each entry visits itself and spawns one child with value-1, forming a chain of
// length value+1. (Use ctx.reserve()+ctx.write() when spawning many children.)
struct Expand {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t value) {
        atomicAdd(&g_visited, 1ull);
        if (value > 0) ctx.spawn(value - 1);
        ctx.kill_task();               // side-effecting terminal: no continuation
        return wrap();
    }
};

// Capacity of each frontier buffer (receives the same args as the functor).
struct Capacity {
    __device__ uint32_t operator()(uint32_t value) { return 1024; }
};

static __global__ void reset_counter() { g_visited = 0; }

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 1'000'000, 100'000ULL, 1024, 128);

    reset_counter<<<1, 1>>>();
    cudaDeviceSynchronize();

    const uint32_t start = 5;                    // chain 5,4,3,2,1,0 -> 6 visits
    flow(exec)
        .frontier(Expand{}, Capacity{})
        .finalize()
        .submit(start);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long n = 0;
    cudaMemcpyFromSymbol(&n, g_visited, sizeof(n));
    std::printf("frontier: visited %llu nodes (expected %u)\n",
                n, start + 1);

    // scoped_runtime owns the executor; no manual free (would double-free).
    return (n == start + 1) ? 0 : 1;
}
