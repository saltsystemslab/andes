// recurse -> reduce coarsening A/B: task-per-node fib(n) and a 4-ary tree leaf
// count into sum_reducer, without .saturate, with .saturate<W>() and with
// .saturate(). Reports the median launch_tasks() time and checks the result.
// Builds against any core with .saturate (no new API used).
#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace andes;

struct Fib {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t n) const {
        if (n < 2) return (uint64_t)n;
        ctx.subtask(Fib{}, n - 1);
        ctx.subtask(Fib{}, n - 2);
        ctx.kill_task();
        return 0ull;
    }
};
struct Tree4 {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t d) const {
        if (d == 0) return 1ull;
        for (int k = 0; k < 4; ++k) ctx.subtask(Tree4{}, d - 1);
        ctx.kill_task();
        return 0ull;
    }
};

using Exec = std::remove_pointer_t<decltype(std::declval<andes::runtime&>().executor())>;

template<uint32_t W, typename Flow>
static auto with_saturate(Flow f) {
    if constexpr (W == 0u) return f;
    else if constexpr (W == 0xFFFFFFFFu) return f.saturate();
    else return f.template saturate<W>();
}

template<uint32_t W, typename Body>
static void run(Exec* ex, const char* name, const char* mode, uint32_t arg, uint64_t expect, int reps) {
    auto f = with_saturate<W>(flow(ex).recurse(Body{})).reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    std::vector<double> t; uint64_t v = 0;
    for (int r = 0; r < reps + 1; ++r) {
        auto h = f.submit(arg);
        cudaDeviceSynchronize();
        auto t0 = std::chrono::high_resolution_clock::now();
        ex->launch_tasks();
        cudaError_t e = cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        if (e != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(e)); std::exit(1); }
        v = h.get();
        if (r > 0) t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    printf("%-6s %-16s %10.3f ms  min %10.3f  result=%llu %s\n", name, mode, t[t.size() / 2], t[0],
           (unsigned long long)v, v == expect ? "PASS" : "FAIL");
}

static uint64_t fib_ref(uint32_t n) { uint64_t a = 0, b = 1; for (uint32_t i = 0; i < n; ++i) { uint64_t c = a + b; a = b; b = c; } return a; }

int main(int argc, char** argv) {
    const uint32_t n = argc > 1 ? (uint32_t)atoi(argv[1]) : 32u;
    const uint32_t d = argc > 2 ? (uint32_t)atoi(argv[2]) : 11u;
    const int reps = argc > 3 ? atoi(argv[3]) : 7;
    andes::runtime rt(andes::runtime_config{}
        .allocator_memory(40ULL << 30)
        .tasks_per_queue(400'000'000).pool_blocks(2'000'000).slots_per_block(1024));
    cudaDeviceSetLimit(cudaLimitStackSize, 65536);
    auto* ex = rt.executor();
    if (!ex) { printf("executor creation failed\n"); return 1; }
    const uint64_t fe = fib_ref(n), te = 1ull << (2 * d);
    run<0u, Fib>(ex, "fib", "none", n, fe, reps);
    run<1024u, Fib>(ex, "fib", "saturate<1024>", n, fe, reps);
    run<16384u, Fib>(ex, "fib", "saturate<16384>", n, fe, reps);
    run<0xFFFFFFFFu, Fib>(ex, "fib", "saturate()", n, fe, reps);
    run<0u, Tree4>(ex, "tree4", "none", d, te, reps);
    run<1024u, Tree4>(ex, "tree4", "saturate<1024>", d, te, reps);
    run<0xFFFFFFFFu, Tree4>(ex, "tree4", "saturate()", d, te, reps);
    return 0;
}
