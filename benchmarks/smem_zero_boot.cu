/**
 * @file smem_zero_boot.cu
 * @brief Regression: the executor boots and runs with zero dynamic shared memory.
 *
 * Builds an Executor with smem_bytes(0) and runs a flow that never calls
 * ctx.allocate() (for_each fan-out -> forwarding transform). The smem_allocator
 * degrades to a null allocator (capacity == 0); the kernels launch with 0
 * dynamic shared memory and must run to completion with the correct result
 * rather than OOB-writing a header or tripping an assert.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target smem_zero_boot
 * Run:   ./benchmarks/smem_zero_boot [N]
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdlib>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                        \
    do { cudaError_t _e = (call);                                               \
         if (_e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                     __LINE__, cudaGetErrorString(_e)); std::exit(2); }         \
    } while (0)

struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int* counter, int n) const { return DIMS<1>(n); }
};
struct Bump {
    template <typename Ctx>
    __device__ CudaTuple<int*, int> operator()(Ctx& ctx, int* counter, int n) const {
        atomicAdd(counter, 1);
        return wrap(counter, n);
    }
};

int main(int argc, char** argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1'000'000;

    andes::scoped_runtime rt(8ULL << 30);

    // The point of the test: zero dynamic shared memory.
    Exec* e = Exec::builder()
                  .max_threads_per_task(1u << 31)
                  .tasks_per_queue((uint32_t)N + 1024u)
                  .pool_blocks(((uint64_t)N * 4 + 1023) / 1024)
                  .slots_per_block(1024)
                  .smem_bytes(0)
                  .build();

    int* d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));

    auto fin = flow(e).for_each(SpawnN{}).transform(Bump{}).finalize();
    fin.submit(d_cnt, N);
    e->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("smem_bytes=0 boot: LAUNCH ERROR: %s\n", cudaGetErrorString(err));
        return 1;
    }

    int got = -1;
    CUDA_CHECK(cudaMemcpy(&got, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    bool ok = (got == N);
    printf("smem_bytes=0 non-allocating flow: counter=%d expect=%d -> %s\n",
           got, N, ok ? "OK" : "FAIL");

    CUDA_CHECK(cudaFree(d_cnt));
    return ok ? 0 : 1;
}
