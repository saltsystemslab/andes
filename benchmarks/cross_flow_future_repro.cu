/**
 * @file cross_flow_future_repro.cu
 * @brief Prove cross-flow future dependency: a SEPARATE downstream flow tied to
 *        a prior flow's result future, resolved in ONE launch_tasks().
 *
 * This is the foundation for andes::load_object(): a "load" flow pulls an object
 * from mapped host memory and exposes it as a SubmissionHandle<T>; a downstream
 * flow takes that handle as an input arg and must DEFER on-device until the load
 * resolves, then run with the unwrapped T. If this works, load_object is just a
 * thin wrapper over the standard flow + finalize_with_result + the existing
 * future-as-dependency machinery (Task::ready/defer/drain_holder_queue/
 * unwrap_future) — no new operator or core surgery.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target cross_flow_future_repro
 * Run:   ./benchmarks/cross_flow_future_repro
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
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

// The pointer is the seed: the transform receives the (mapped) host pointer and
// dereferences it on-device, emitting the loaded value as the flow's result.
template <typename T>
struct DerefLoad {
    template <typename Ctx>
    __device__ CudaTuple<T> operator()(Ctx& ctx, const T* p) const {
        return wrap(*p);
    }
};

// Prototype of andes::load_object: submit a 1-op pull flow and return the future
// handle WITHOUT launching. The caller wires dependents and launches once.
template <typename T>
static SubmissionHandle<T> load_object(Exec* exec, const T* mapped_dev_ptr) {
    return flow(exec)
        .transform(DerefLoad<T>{})
        .finalize_with_result()
        .submit(mapped_dev_ptr);
}

// Downstream consumer: receives the loaded int (unwrapped from the future) and
// writes a derived value to a device output slot.
struct UseInt {
    int* out;
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int loaded) const {
        *out = loaded * 7;
        return wrap(0);
    }
};

// ---------------------------------------------------------------------------
// Test 2: a for_each-PARALLEL load (thread count sized to the object). close()
// is a barrier that forwards one thread's value after ALL copy tasks finish, so
// finalize_with_result() yields a future<int*> ON the loaded buffer — the
// downstream flow defers on it. This is the load_buffer<T> shape.
// ---------------------------------------------------------------------------
struct CopyJob {
    const int* src;       // mapped host array, device-side alias
    int*       dst;       // device destination buffer
    uint32_t   n;         // element count
    uint32_t   num_tasks; // for_each grid width (thread count sized to n)
};

// for_each over the object size: spawn enough tasks to cover n elements.
struct SpawnBySize {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, CopyJob j) const {
        return DIMS<1>(j.num_tasks);
    }
};

// Each task copies its grid-stride slice from mapped host mem into the device
// buffer, then forwards the destination pointer; close() picks one thread's.
template <uint32_t BLK>
struct CopyChunkR {
    template <typename Ctx>
    __device__ CudaTuple<int*> operator()(Ctx& ctx, CopyJob j) const {
        auto     team   = ctx.get_block_team();
        uint64_t task   = ctx.get_coords()[0];
        uint64_t gtid   = task * BLK + team.thread_rank();
        uint64_t stride = static_cast<uint64_t>(j.num_tasks) * BLK;
        for (uint64_t i = gtid; i < j.n; i += stride) j.dst[i] = j.src[i];
        return wrap(j.dst);
    }
};

// Re-emit the forwarded pointer so the terminal is a clean transform whose
// finalize_with_result() future carries the loaded device buffer pointer.
struct EmitPtr {
    template <typename Ctx>
    __device__ CudaTuple<int*> operator()(Ctx& ctx, int* buf) const {
        return wrap(buf);
    }
};

// load_buffer<T>: parallel device-thread pull whose future (on the device
// buffer pointer) resolves only after the whole copy completes.
template <uint32_t BLK>
static SubmissionHandle<int*> load_buffer(Exec* exec, CopyJob job) {
    return flow(exec)
        .for_each(SpawnBySize{})
        .transform(op(CopyChunkR<BLK>{}).template block<BLK>())
        .close()
        .transform(EmitPtr{})
        .finalize_with_result()
        .submit(job);
}

// Downstream consumer gated on the load completion: receives the loaded device
// buffer pointer (unwrapped from the future) only once the copy is done.
struct CheckEnds {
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
                     .max_threads_per_task(1u << 31)
                     .tasks_per_queue(1024)
                     .pool_blocks(64)
                     .slots_per_block(256)
                     .build();

    // Mapped host scalar (device-thread readable, zero-copy).
    int* h_obj = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_obj, sizeof(int), cudaHostAllocMapped));
    *h_obj = 6;
    int* d_obj = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_obj, h_obj, 0));

    int* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(int)));

    printf("\n=== cross-flow future dependency ===\n");
    printf("host object = %d\n", *h_obj);

    // 1) submit the load flow -> future on the loaded object (does NOT launch).
    auto loaded = load_object<int>(exec, d_obj);

    // 2) submit a downstream flow that depends on that future. Its first task
    //    has an unresolved DeviceFuture<int>* input, so it must defer until the
    //    load runs and sets the future — all within the single launch below.
    flow(exec).transform(UseInt{d_out}).finalize().submit(loaded);

    // 3) one drain runs BOTH in dependency order.
    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    int out = -1;
    CUDA_CHECK(cudaMemcpy(&out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    int future_val = loaded.get();  // host-side read of the resolved future

    int expect_future = *h_obj;        // 6
    int expect_out    = (*h_obj) * 7;  // 42
    printf("future value      = %-4d (expected %d)  %s\n", future_val, expect_future,
           future_val == expect_future ? "OK" : "FAIL");
    printf("downstream output = %-4d (expected %d)  %s\n", out, expect_out,
           out == expect_out ? "OK" : "FAIL");

    bool ok1 = (future_val == expect_future) && (out == expect_out);
    printf("RESULT 1: %s\n", ok1 ? "cross-flow future dependency WORKS" : "DEPENDENCY BROKEN");

    // ----- Test 2: for_each-parallel load_buffer -> future<int*> -> dependent -----
    printf("\n=== for_each-parallel load_buffer + dependent flow ===\n");
    const uint32_t N = 4096;
    int* h_arr = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_arr, N * sizeof(int), cudaHostAllocMapped));
    for (uint32_t i = 0; i < N; ++i) h_arr[i] = static_cast<int>(i * 3 + 1);
    int* d_arr_mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_arr_mapped, h_arr, 0));

    int* d_buf = nullptr;  // device-resident destination for the loaded array
    CUDA_CHECK(cudaMalloc(&d_buf, N * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_buf, 0xCD, N * sizeof(int)));

    int* d_out2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out2, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_out2, 0, sizeof(int)));

    CopyJob job{d_arr_mapped, d_buf, N, /*num_tasks=*/64};
    auto buf_future = load_buffer<256>(exec, job);                       // SubmissionHandle<int*>
    flow(exec).transform(CheckEnds{d_out2, (int)N}).finalize().submit(buf_future);

    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    int out2 = -1;
    CUDA_CHECK(cudaMemcpy(&out2, d_out2, sizeof(int), cudaMemcpyDeviceToHost));
    int expect_out2 = h_arr[0] + h_arr[N - 1];
    printf("dependent output  = %-8d (expected %d)  %s\n", out2, expect_out2,
           out2 == expect_out2 ? "OK" : "FAIL");
    bool ok2 = (out2 == expect_out2);
    printf("RESULT 2: %s\n",
           ok2 ? "for_each-parallel load -> future -> dependent WORKS"
               : "load_buffer dependency BROKEN");

    CUDA_CHECK(cudaFree(d_out2));
    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFreeHost(h_arr));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFreeHost(h_obj));
    return (ok1 && ok2) ? 0 : 1;
}
