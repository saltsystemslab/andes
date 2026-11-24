// recurse -> close coarsening demo (.saturate without a reducer).
//
// Two task-per-node searches whose work is side effects only (the Madison
// shape: every node kills itself, results are never consumed):
//   balanced : 4-ary tree of depth D, each leaf bumps a counter
//   uts      : unbalanced binomial tree (UTS T2-like): the root has B0 children,
//              every other node has M children with probability Q (hash-decided),
//              so the tree is deep and irregular; each node bumps a counter
// Each runs with no .saturate, .saturate<W>() for several W, and .saturate()
// (runtime knee). Reported: launch_tasks() time (median of reps), nodes run,
// nodes run inline under a fold, tasks spawned (= nodes - folded), executor
// rounds, and whether the auto knee latched.
//
// Build (sm_120):
//   nvcc -O3 -DNDEBUG -std=c++20 -rdc=true --extended-lambda --expt-relaxed-constexpr \
//        -arch=sm_120 -I<andes>/include -I<gallatin>/include -I<gpu_error>/include \
//        recurse_close_fold_bench.cu -o recurse_close_fold_bench -lcudadevrt
#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace andes;

__device__ unsigned long long g_nodes = 0, g_leaves = 0, g_folded = 0;

template<typename Ctx>
__device__ __forceinline__ void note_node() {
    atomicAdd(&g_nodes, 1ull);
    if constexpr (andes::is_fold_ctx_v<Ctx>) atomicAdd(&g_folded, 1ull);
}

struct Balanced {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        note_node<Ctx>();
        if (depth == 0) atomicAdd(&g_leaves, 1ull);
        else for (uint32_t k = 0; k < 4; ++k) ctx.subtask(Balanced{}, depth - 1);
        ctx.kill_task();
        return wrap();
    }
};

__host__ __device__ inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

#ifndef UTS_B0
#define UTS_B0 4096u
#endif
#ifndef UTS_M
#define UTS_M 4u
#endif
#ifndef UTS_Q_PERMILLE   // Q * 1e6; M*Q < 1 keeps the tree finite
#define UTS_Q_PERMILLE 249500u
#endif

struct Uts {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint64_t id, uint32_t depth) const {
        note_node<Ctx>();
        const uint64_t h = mix64(id);
        const uint32_t nchild = (depth == 0) ? UTS_B0
                              : ((h % 1000000u) < UTS_Q_PERMILLE ? UTS_M : 0u);
        if (nchild == 0) atomicAdd(&g_leaves, 1ull);
        for (uint32_t k = 0; k < nchild; ++k) ctx.subtask(Uts{}, mix64(h + k + 1), depth + 1);
        ctx.kill_task();
        return wrap();
    }
};

using Exec = std::remove_pointer_t<decltype(std::declval<andes::runtime&>().executor())>;

struct Row { double ms; unsigned long long nodes, leaves, folded; unsigned rounds, knee; };

static void reset_counters() {
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(g_nodes, &z, sizeof(z));
    cudaMemcpyToSymbol(g_leaves, &z, sizeof(z));
    cudaMemcpyToSymbol(g_folded, &z, sizeof(z));
    cudaDeviceSynchronize();
}
template<typename T> static T rd(const T& sym) { T v{}; cudaMemcpyFromSymbol(&v, sym, sizeof(T)); return v; }

template<uint32_t W, typename Flow>
static auto with_saturate(Flow f) {
    if constexpr (W == 0u) return f;
    else if constexpr (W == 0xFFFFFFFFu) return f.saturate();
    else return f.template saturate<W>();
}

template<uint32_t W, typename Body, typename... Args>
static Row run_mode(Exec* ex, int reps, Args... args) {
    auto f = with_saturate<W>(flow(ex).recurse(Body{})).close().finalize();
    std::vector<double> t;
    Row row{};
    for (int r = 0; r < reps + 1; ++r) {   // first run = warm-up
        reset_counters();
        f.submit(args...);
        cudaDeviceSynchronize();
        auto t0 = std::chrono::high_resolution_clock::now();
        ex->launch_tasks();
        cudaError_t e = cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        if (e != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(e)); std::exit(1); }
        if (r > 0) t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        row.nodes = rd(g_nodes); row.leaves = rd(g_leaves); row.folded = rd(g_folded);
        cudaMemcpy(&row.rounds, &ex->auto_round, sizeof(unsigned), cudaMemcpyDeviceToHost);
        cudaMemcpy(&row.knee, &ex->auto_saturated, sizeof(unsigned), cudaMemcpyDeviceToHost);
    }
    std::sort(t.begin(), t.end());
    row.ms = t[t.size() / 2];
    return row;
}

static void print_row(const char* tree, const char* mode, const Row& r, double base_ms) {
    printf("%-9s %-14s %10.3f ms  x%6.2f  nodes=%llu leaves=%llu folded=%llu tasks=%llu rounds=%u knee=%u\n",
           tree, mode, r.ms, base_ms / r.ms, r.nodes, r.leaves, r.folded, r.nodes - r.folded, r.rounds, r.knee);
}

template<typename Body, typename... Args>
static void sweep(Exec* ex, const char* tree, int reps, Args... args) {
    Row b = run_mode<0u, Body>(ex, reps, args...);
    print_row(tree, "none", b, b.ms);
    print_row(tree, "saturate<64>",   run_mode<64u, Body>(ex, reps, args...), b.ms);
    print_row(tree, "saturate<1024>", run_mode<1024u, Body>(ex, reps, args...), b.ms);
    print_row(tree, "saturate<16384>", run_mode<16384u, Body>(ex, reps, args...), b.ms);
    print_row(tree, "saturate()",     run_mode<0xFFFFFFFFu, Body>(ex, reps, args...), b.ms);
}

int main(int argc, char** argv) {
    const uint32_t depth = argc > 1 ? (uint32_t)atoi(argv[1]) : 11u;
    const int reps = argc > 2 ? atoi(argv[2]) : 5;
    andes::runtime rt(andes::runtime_config{}
        .allocator_memory(40ULL << 30)
        .tasks_per_queue(400'000'000).pool_blocks(2'000'000).slots_per_block(1024));
    auto* ex = rt.executor();
    if (!ex) { printf("executor creation failed\n"); return 1; }
    printf("heartbeat_ns=%d fold_stack_bytes=%d balanced depth=%u uts B0=%u M=%u Q=%u/1e6 reps=%d\n",
           (int)ANDES_RECURSE_HEARTBEAT_NS, (int)ANDES_FOLD_STACK_BYTES, depth, UTS_B0, UTS_M, UTS_Q_PERMILLE, reps);
    sweep<Balanced>(ex, "balanced", reps, depth);
    sweep<Uts>(ex, "uts", reps, (uint64_t)1, (uint32_t)0);
    printf("heartbeat_splits=%llu\n", andes::heartbeat_splits(true));
    return 0;
}
