/**
 * @file load_op_demo.cu
 * @brief Exercise the mid-flow `.load(fn)` operator (flow.cuh + load.cuh).
 *
 * fn maps the upstream value to an andes::host_span<T> (what to fetch); .load
 * pulls it device-side (for_each whose width auto-scales to the span) and
 * forwards an andes::device_span<T> to the next op. The span here is large
 * enough to spawn many copy tasks, exercising the for_each + close path.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target load_op_demo
 * Run:   ./benchmarks/load_op_demo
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

// Upstream-driven addressing: pick which row of a [R x W] host matrix to fetch.
struct PickRow {
    const int* base;
    int        W;
    template <typename Ctx>
    __device__ host_span<int> operator()(Ctx& ctx, int row) const {
        return host_span<int>{base + static_cast<uint64_t>(row) * W,
                              static_cast<uint64_t>(W)};
    }
};

// Consume the loaded device_span: sum it (integer add => order-independent, so
// the exact check is stable regardless of how the parallel load striped it),
// then reclaim the buffer (.load hands ownership to the consumer).
struct SumSpan {
    unsigned long long* out;
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, device_span<int> sp) const {
        unsigned long long acc = 0;
        for (uint64_t i = 0; i < sp.n; ++i) acc += static_cast<unsigned long long>(sp.data[i]);
        *out = acc;
        andes::global_free(sp.data);  // consumer reclaims the loaded buffer
        return wrap(0);
    }
};

int main() {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder()
                     .max_threads_per_task(1u << 31)  // inner for_each spawn needs many queues
                     .tasks_per_queue(4096)
                     .pool_blocks(256)
                     .slots_per_block(256)
                     .build();

    const int R = 4, W = 1 << 18;  // 262144-wide rows -> ~128 copy tasks (multi-task for_each)
    int* h_mat = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_mat, (size_t)R * W * sizeof(int), cudaHostAllocMapped));
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < W; ++i) h_mat[(size_t)r * W + i] = i & 255;
    int* d_mat = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_mat, h_mat, 0));

    unsigned long long* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(unsigned long long)));

    const int row = 2;
    // .load(fn) is the source: the seed (row) tells fn which row to fetch.
    flow(exec)
        .load(PickRow{d_mat, W})        // int row -> device_span<int> (auto-scaled pull)
        .transform(SumSpan{d_out})
        .finalize()
        .submit(row);

    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long out = 0;
    CUDA_CHECK(cudaMemcpy(&out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
    unsigned long long expect = 0;
    for (int i = 0; i < W; ++i) expect += (unsigned long long)(h_mat[(size_t)row * W + i]);

    printf("\n=== .load(fn) mid-flow operator (auto-scaled for_each) ===\n");
    printf("row %d width %d, sum of fetched row = %llu (expected %llu)  %s\n",
           row, W, out, expect, out == expect ? "OK" : "FAIL");
    printf("RESULT: %s\n", out == expect ? ".load(fn) WORKS" : "FAILED");

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFreeHost(h_mat));
    return out == expect ? 0 : 1;
}
