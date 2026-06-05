/**
 * @file load_object_demo.cu
 * @brief Exercise andes::load_object / load_buffer (include/andes/operations/load.cuh).
 *
 * Demonstrates the future-as-dependency model: submit a load, submit a flow that
 * depends on the load's future, launch once.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target load_object_demo
 * Run:   ./benchmarks/load_object_demo
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/load.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdlib>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct TimesSeven {
    int* out;
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        *out = v * 7;
        return wrap(0);
    }
};

struct SumEnds {
    int* out;
    int  n;
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, const int* buf) const {
        *out = buf[0] + buf[n - 1];
        return wrap(0);
    }
};

int main() {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder()
                     .max_threads_per_task(1u << 31)  // cover load_buffer's spawn bucket
                     .tasks_per_queue(4096)
                     .pool_blocks(128)
                     .slots_per_block(256)
                     .build();

    // --- load_object: scalar future ---
    int* h_obj = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_obj, sizeof(int), cudaHostAllocMapped));
    *h_obj = 9;
    int* d_obj = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_obj, h_obj, 0));

    int* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(int)));

    auto v = andes::load_object(exec, d_obj);              // SubmissionHandle<int>
    flow(exec).transform(TimesSeven{d_out}).finalize().submit(v);

    // --- load_buffer: array future on a fresh device buffer ---
    const std::size_t N = 1u << 20;  // 1M ints
    int* h_arr = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_arr, N * sizeof(int), cudaHostAllocMapped));
    for (std::size_t i = 0; i < N; ++i) h_arr[i] = static_cast<int>(i + 1);
    int* d_arr = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_arr, h_arr, 0));

    int* d_out2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out2, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_out2, 0, sizeof(int)));

    auto loaded = andes::load_buffer(exec, d_arr, N);      // LoadedBuffer<int>
    flow(exec).transform(SumEnds{d_out2, (int)N}).finalize().submit(loaded.future);

    // One launch drains both loads and both dependents in dependency order.
    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    int out = -1, out2 = -1;
    CUDA_CHECK(cudaMemcpy(&out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out2, d_out2, sizeof(int), cudaMemcpyDeviceToHost));
    int loaded_scalar = v.get();

    int exp_scalar = *h_obj, exp_out = (*h_obj) * 7;
    int exp_out2 = h_arr[0] + h_arr[N - 1];

    printf("\n=== load_object / load_buffer demo ===\n");
    printf("load_object: future=%-3d (exp %d) %s | downstream=%-3d (exp %d) %s\n",
           loaded_scalar, exp_scalar, loaded_scalar == exp_scalar ? "OK" : "FAIL",
           out, exp_out, out == exp_out ? "OK" : "FAIL");
    printf("load_buffer: downstream sum-ends=%-12d (exp %d) %s\n",
           out2, exp_out2, out2 == exp_out2 ? "OK" : "FAIL");

    bool ok = loaded_scalar == exp_scalar && out == exp_out && out2 == exp_out2;
    printf("RESULT: %s\n", ok ? "load_object/load_buffer WORK" : "FAILED");

    // `loaded` frees its device buffer here when it leaves scope (post-launch).
    CUDA_CHECK(cudaFree(d_out2));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFreeHost(h_arr));
    CUDA_CHECK(cudaFreeHost(h_obj));
    return ok ? 0 : 1;
}
