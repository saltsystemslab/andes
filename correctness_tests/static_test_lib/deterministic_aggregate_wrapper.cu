#include "deterministic_aggregate_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ─── Test 1: for_each(N).transform(*2).deterministic_aggregate ────────────
namespace {
struct CopyVectorOut {
    int* dst;
    uint64_t* out_size;
    template<typename Ctx, typename T>
    __device__ CudaTuple<int> operator()(Ctx& ctx, ConcurrentVector<T>* vec) const {
        // Single-thread: copy the device vector into the host-visible buffer.
        // ConcurrentVector exposes size() and operator[] for random access.
        uint64_t n = vec->size();
        *out_size = n;
        for (uint64_t i = 0; i < n; ++i) {
            dst[i] = (*vec)[i];
        }
        return wrap(0);
    }
};
}  // namespace

int test_det_agg_for_each_doubled() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 16;
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) -> int {
            return static_cast<int>(ctx.get_task_id()) * 2;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(N)) {
        fprintf(stderr, "[det_agg_for_each_doubled] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), N);
        ret = TEST_FAILURE;
    } else {
        for (int i = 0; i < N; ++i) {
            if (d_buf[i] != i * 2) {
                fprintf(stderr, "[det_agg_for_each_doubled] vec[%d]=%d, expected %d\n",
                        i, d_buf[i], i * 2);
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ─── Test 2: float bitwise stability across runs ──────────────────────────
namespace {
struct CopyFloatVectorOut {
    float* dst;
    uint64_t* out_size;
    template<typename Ctx, typename T>
    __device__ CudaTuple<int> operator()(Ctx& ctx, ConcurrentVector<T>* vec) const {
        uint64_t n = vec->size();
        *out_size = n;
        for (uint64_t i = 0; i < n; ++i) {
            dst[i] = (*vec)[i];
        }
        return wrap(0);
    }
};
}  // namespace

static bool run_det_agg_float_once(float* out_buf, uint64_t* out_size_dev) {
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 8192,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256);
    if (!executor) return false;

    constexpr int N = 1024;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) -> float {
            // Mixed-magnitude: low and high bits differ across positions so a
            // reorder would produce a different byte pattern in the vector.
            uint64_t tid = ctx.get_task_id();
            return (tid & 1u) ? (1.0e-6f * static_cast<float>(tid))
                              : (1.0e6f  + static_cast<float>(tid));
        })
        .transform(CopyFloatVectorOut{out_buf, out_size_dev});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);
    return true;
}

int test_det_agg_float_bitwise_stable() {
    ensure_allocator_initialized();
    constexpr int kRuns = 16;
    constexpr int N = 1024;
    float* first;
    float* curr;
    uint64_t* d_size;
    cudaMallocManaged(&first, N * sizeof(float));
    cudaMallocManaged(&curr,  N * sizeof(float));
    cudaMallocManaged(&d_size, sizeof(uint64_t));

    if (!run_det_agg_float_once(first, d_size) || *d_size != N) {
        fprintf(stderr, "[det_agg_float_bitwise_stable] first run did not produce N elements (size=%llu)\n",
                static_cast<unsigned long long>(*d_size));
        cudaFree(first); cudaFree(curr); cudaFree(d_size);
        return TEST_FAILURE;
    }

    int ret = TEST_SUCCESS;
    for (int r = 1; r < kRuns; ++r) {
        if (!run_det_agg_float_once(curr, d_size) || *d_size != N) {
            fprintf(stderr, "[det_agg_float_bitwise_stable] run %d size mismatch\n", r);
            ret = TEST_FAILURE;
            break;
        }
        if (std::memcmp(first, curr, N * sizeof(float)) != 0) {
            // Find first differing index for diagnostics.
            for (int i = 0; i < N; ++i) {
                if (std::memcmp(&first[i], &curr[i], sizeof(float)) != 0) {
                    uint32_t a, b;
                    std::memcpy(&a, &first[i], sizeof(a));
                    std::memcpy(&b, &curr[i], sizeof(b));
                    fprintf(stderr, "[det_agg_float_bitwise_stable] run %d differs at i=%d (first=%08x, this=%08x)\n",
                            r, i, a, b);
                    break;
                }
            }
            ret = TEST_FAILURE;
            break;
        }
    }
    cudaFree(first); cudaFree(curr); cudaFree(d_size);
    return ret;
}
