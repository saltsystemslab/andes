// Probe: can we compile a self-contained andes map->reduce program with a raw
// nvcc invocation (no CMake), given only the -I flags scraped from
// compile_commands.json? This is the foundational unblock for a Python->GPU JIT:
// if this compiles+runs standalone, the JIT just needs to codegen this shape and
// reuse the same nvcc command. Mirrors examples/reduce_sum.cu's API.
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cstdio>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

// for_each: spawn one task per array element.
struct PySpawn {
    int n;
    template<class C> __device__ DIMS<1> operator()(C&, int) const { return DIMS<1>((uint32_t)n); }
};
// map: x = in[coord]; emit f(x). Here f(x) = x*2 (stands in for a transpiled lambda).
struct PyMap {
    const int* in;
    template<class C> __device__ CudaTuple<int> operator()(C& ctx, int) const {
        int x = in[ctx.get_coords()[0]];
        return wrap(x * 2);
    }
};
// reduce: sum (stands in for a transpiled (a,b)->a+b + its atomic commit).
struct PyReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

int main() {
    int n = 1000;
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();
    if (!e) { std::printf("exec build failed\n"); return 2; }

    std::vector<int> h(n);
    for (int i = 0; i < n; i++) h[i] = i;
    int* d = nullptr;
    cudaMalloc(&d, n * sizeof(int));
    cudaMemcpy(d, h.data(), n * sizeof(int), cudaMemcpyHostToDevice);

    auto fin = flow(e).for_each(PySpawn{n})
                      .transform(PyMap{d})
                      .reduce(ReducerWrapper<PyReducer>{})
                      .finalize_with_result();
    auto handle = fin.submit(0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int r = handle.get();

    long long expect = 0;
    for (int i = 0; i < n; i++) expect += (long long)i * 2;
    std::printf("map(x*2).reduce(+) over 0..%d = %d (expect %lld) %s\n",
                n, r, expect, (long long)r == expect ? "PASS" : "FAIL");
    cudaFree(d);
    return ((long long)r == expect) ? 0 : 1;
}
