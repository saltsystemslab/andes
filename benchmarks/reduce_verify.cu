/**
 * @file reduce_verify.cu
 * @brief Exercise + verify the typed_reduce_kernel fast path over a large N.
 *
 * The unit reduce tests only reduce ~10 elements — below the ExecutorBlockSize
 * (256) threshold — so they take the SLOW reduce path and never hit
 * typed_reduce_kernel. This reduces a large N (>256) over a transform->reduce
 * chain (the "generic transform chain then reduce" shape the typed path
 * targets), which forces the single-task fast path, and checks the sum is
 * correct. A regression in the typed kernel would produce a wrong sum here.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target reduce_verify
 * Run:   ./benchmarks/reduce_verify [N]
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdlib>
#include <cstdint>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                        \
    do { cudaError_t _e = (call);                                               \
         if (_e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                     __LINE__, cudaGetErrorString(_e)); std::exit(2); }         \
    } while (0)

// Fast-path reducer: identity/combine/commit => reducer_has_fast_path_v is true
// => the REDUCE holder advertises supports_fast_reduce => typed_reduce_kernel.
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd(reinterpret_cast<unsigned long long*>(acc), (unsigned long long)v);
    }
};

struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int n) const { return DIMS<1>(n); }
};
struct One {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, int n) const { return wrap((uint64_t)1); }
};

int main(int argc, char** argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1'000'000;   // >> 256 -> forces the typed path

    andes::scoped_runtime rt(8ULL << 30);

    Exec* e = Exec::builder()
                  .max_threads_per_task(1u << 31)
                  .tasks_per_queue((uint32_t)N + 1024u)
                  .pool_blocks(((uint64_t)N * 4 + 1023) / 1024)
                  .slots_per_block(1024)
                  .build();

    auto fin = flow(e).for_each(SpawnN{}).transform(One{})
                      .reduce(ReducerWrapper<SumU64>{})
                      .finalize_with_result();
    auto h = fin.submit(N);
    e->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    uint64_t got = h.get();
    bool ok = (got == (uint64_t)N);
    printf("reduce (for_each->transform->reduce) N=%d  sum=%llu  expect=%d  -> %s\n",
           N, (unsigned long long)got, N, ok ? "OK" : "FAIL");

    return ok ? 0 : 1;
}
