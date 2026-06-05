/**
 * @file load_op_proto.cu
 * @brief Prototype the desugaring of a mid-flow `.load(fn)` operator.
 *
 * `.transform(...).load(fn).transform(...)` should desugar to:
 *   .transform(...)
 *   .device_subflow([fn]{ s = fn(ctx,args); pull s -> device buffer; return future<device_span> })
 *   .transform(...)
 * i.e. a device_subflow functor that (1) runs fn to learn what host span to
 * fetch, (2) allocates a device buffer, (3) submits an inner block-parallel
 * copy flow with a future, and (4) returns that future. The outer chain's next
 * op then defers on the future and receives the loaded device_span<T>.
 *
 * This proves the desugaring end-to-end BEFORE adding .load() sugar to flow.cuh.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target load_op_proto
 * Run:   ./benchmarks/load_op_proto
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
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

// Descriptors that flow through the chain.
template <typename T> struct host_span   { const T* data; uint64_t n; };
template <typename T> struct device_span { T* data;       uint64_t n; };

template <typename T> struct LoadJob { const T* src; T* dst; uint64_t n; };

// Inner load flow's only op: block-parallel grid-stride copy src->dst, emit the
// loaded device_span as the flow's result.
template <typename T, uint32_t BLK>
struct SpanCopyEmit {
    template <typename Ctx>
    __device__ CudaTuple<device_span<T>> operator()(Ctx& ctx, LoadJob<T> j) const {
        auto team = ctx.get_block_team();
        for (uint64_t i = team.thread_rank(); i < j.n; i += BLK) j.dst[i] = j.src[i];
        return wrap(device_span<T>{j.dst, j.n});
    }
};

// The device_subflow functor that `.load(fn)` would generate. Here fn is folded
// in: it "decides" to fetch the whole [base, n) span. Returns a future on the
// loaded device buffer.
template <uint32_t BLK>
struct LoadProto {
    Exec*        exec;
    const float* base;
    uint64_t     n;

    template <typename Ctx>
    __device__ DeviceFuture<device_span<float>>* operator()(Ctx& ctx, int /*idx*/) const {
        host_span<float> s{base, n};                       // = fn(ctx, args...)
        float* dst = static_cast<float*>(andes::global_malloc(s.n * sizeof(float)));

        auto f   = flow(exec).transform(op(SpanCopyEmit<float, BLK>{}).template block<BLK>());
        auto fin = f.device_finalize();
        auto* fut = decltype(fin)::template make_future<device_span<float>>();
        fin.submit_with_future(ctx.round, fut, LoadJob<float>{s.data, dst, s.n});
        return fut;
    }
};

// Downstream consumer: receives the loaded device_span and sums it.
struct SumSpan {
    float* out;
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, device_span<float> sp) const {
        float acc = 0.f;
        for (uint64_t i = 0; i < sp.n; ++i) acc += sp.data[i];
        *out = acc;
        return wrap(0);
    }
};

int main() {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder()
                     .max_threads_per_task(1u << 31)
                     .tasks_per_queue(4096)
                     .pool_blocks(128)
                     .slots_per_block(256)
                     .build();

    const uint64_t N = 1024;
    float* h_arr = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_arr, N * sizeof(float), cudaHostAllocMapped));
    for (uint64_t i = 0; i < N; ++i) h_arr[i] = static_cast<float>(i + 1);
    float* d_arr = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_arr, h_arr, 0));

    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

    // outer flow: (seed) -> device_subflow load -> consume device_span
    flow(exec)
        .device_subflow(LoadProto<256>{exec, d_arr, N})
        .transform(SumSpan{d_out})
        .finalize()
        .submit(0);

    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    float out = -1.f;
    CUDA_CHECK(cudaMemcpy(&out, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    float expect = static_cast<float>(N * (N + 1) / 2);  // sum 1..N

    printf("\n=== mid-flow .load() desugaring prototype ===\n");
    printf("loaded-span sum = %.1f (expected %.1f)  %s\n", out, expect,
           out == expect ? "OK" : "FAIL");
    printf("RESULT: %s\n",
           out == expect ? "device_subflow load -> device_span -> consumer WORKS"
                         : "DESUGARING BROKEN");

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFreeHost(h_arr));
    return out == expect ? 0 : 1;
}
