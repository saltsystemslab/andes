// Hand-written Andes n-queens as a bitmask BFS flow — the EXACT algorithm the
// Python flow builder generates (for_each(N).transform(place).filter(valid) per
// row, board = 3 shifted N-bit masks + validity bit in one long long). This is
// the fair floor for the JIT: same algorithm, hand-written, same GPU. Times
// launch_tasks only (best of 3).
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

template<int N>
struct Spawn {
    template<class C, class... A> __device__ DIMS<1> operator()(C&, A...) const {
        return DIMS<1>((uint32_t)N);
    }
};

template<int N>
struct Place {
    template<class C> __device__ CudaTuple<long long> operator()(C& ctx, long long board) const {
        const long long full = (1LL << N) - 1;
        long long col  = (long long)ctx.get_task_id();
        long long ld   = board & full;
        long long cols = (board >> 16) & full;
        long long rd   = (board >> 32) & full;
        long long freem = (~(ld | cols | rd)) & full;
        long long bit  = 1LL << col;
        long long ok   = (freem >> col) & 1;
        long long nld  = ((ld | bit) << 1) & full;
        long long ncol = (cols | bit) & full;
        long long nrd  = ((rd | bit) >> 1) & full;
        return wrap(nld | (ncol << 16) | (nrd << 32) | (ok << 60));
    }
};

template<int N>
struct Valid {
    template<class C> __device__ bool operator()(C&, long long board) const {
        return ((board >> 60) & 1) == 1;
    }
};

struct One {
    template<class C> __device__ CudaTuple<long long> operator()(C&, long long) const { return wrap(1LL); }
};

struct Sum {
    using value_type = long long;
    __host__ __device__ static value_type identity() { return 0; }
    __device__ static value_type combine(value_type a, value_type b) { return a + b; }
    __device__ static void commit(value_type* acc, value_type v) {
        atomicAdd((unsigned long long*)acc, (unsigned long long)v);
    }
};

template<int N, int R>
struct Build {
    template<class F> static auto apply(F f) {
        auto nf = f.transform(Place<N>{}).filter(Valid<N>{});
        if constexpr (R + 1 < N) return Build<N, R + 1>::apply(nf.for_each(Spawn<N>{}));
        else return nf.transform(One{}).reduce(ReducerWrapper<Sum>{});
    }
};

template<int N>
static void run(Exec* e) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto build = [&]() {
        return Build<N, 0>::apply(flow(e).for_each(Spawn<N>{})).finalize_with_result();
    };
    { auto f = build(); auto h = f.submit((long long)0); e->launch_tasks(); cudaDeviceSynchronize(); (void)h.get(); }
    double best = 1e18; long long res = 0;
    for (int it = 0; it < 3; it++) {
        auto f = build();
        cudaEventRecord(a);
        auto h = f.submit((long long)0); e->launch_tasks();
        cudaEventRecord(b); cudaEventSynchronize(b);
        res = h.get();
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        if (ms < best) best = ms;
    }
    printf("HAND flow-BFS N=%d : %lld solutions   %.2f ms\n", N, res, best);
}

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();
    run<11>(e);
    run<12>(e);
    run<13>(e);
    return 0;
}
