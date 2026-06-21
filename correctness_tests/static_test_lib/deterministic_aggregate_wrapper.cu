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
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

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
    template<typename Ctx, typename V>
    __device__ CudaTuple<int> operator()(Ctx& ctx, V* vec) const {
        // Single-thread: copy the result into the host-visible buffer.
        // det_aggregate's result type exposes size() + operator[].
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
    template<typename Ctx, typename V>
    __device__ CudaTuple<int> operator()(Ctx& ctx, V* vec) const {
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

// ─── Phase 2 tests ────────────────────────────────────────────────────────

// Test 3: each leaf emits 3 elements via a LocalVector.
int test_det_agg_constant_count_per_leaf() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 16;
    constexpr int K = 3;
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * K * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N * K; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) {
            auto* v = ctx.template get_shared_vector<int>(K);
            int tid = static_cast<int>(ctx.get_task_id());
            v->push_back(tid);
            v->push_back(tid * 10);
            v->push_back(tid * 100);
            return v;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(N * K)) {
        fprintf(stderr, "[det_agg_constant_count] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), N * K);
        ret = TEST_FAILURE;
    } else {
        for (int k = 0; k < N; ++k) {
            int expected[K] = { k, k * 10, k * 100 };
            for (int j = 0; j < K; ++j) {
                int idx = k * K + j;
                if (d_buf[idx] != expected[j]) {
                    fprintf(stderr, "[det_agg_constant_count] vec[%d]=%d, expected %d (leaf=%d, j=%d)\n",
                            idx, d_buf[idx], expected[j], k, j);
                    ret = TEST_FAILURE;
                    break;
                }
            }
            if (ret == TEST_FAILURE) break;
        }
    }
    cudaFree(d_buf); cudaFree(d_size);
    return ret;
}

// Test 4: leaf k emits k elements (0..k-1). Output is packed in slot order.
int test_det_agg_variable_count_per_leaf() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 12;
    constexpr int TOTAL = N * (N - 1) / 2;  // = 66
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, TOTAL * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < TOTAL; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) {
            uint64_t tid = ctx.get_task_id();
            // Capacity hint: max N elements.
            auto* v = ctx.template get_shared_vector<int>(N);
            for (uint64_t j = 0; j < tid; ++j) {
                v->push_back(static_cast<int>(j));
            }
            return v;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(TOTAL)) {
        fprintf(stderr, "[det_agg_variable_count] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), TOTAL);
        ret = TEST_FAILURE;
    } else {
        int idx = 0;
        for (int k = 0; k < N && ret == TEST_SUCCESS; ++k) {
            for (int j = 0; j < k; ++j, ++idx) {
                if (d_buf[idx] != j) {
                    fprintf(stderr, "[det_agg_variable_count] vec[%d]=%d, expected %d (leaf=%d, j=%d)\n",
                            idx, d_buf[idx], j, k, j);
                    ret = TEST_FAILURE;
                    break;
                }
            }
        }
    }
    cudaFree(d_buf); cudaFree(d_size);
    return ret;
}

// Test 5: even-tid leaves emit nothing; odd-tid leaves emit their tid once.
int test_det_agg_some_empty_leaves() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 16;
    constexpr int EXPECTED = N / 2;  // odd leaves contribute 1 each
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) {
            auto* v = ctx.template get_shared_vector<int>(1);
            uint64_t tid = ctx.get_task_id();
            if (tid & 1u) v->push_back(static_cast<int>(tid));
            return v;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(EXPECTED)) {
        fprintf(stderr, "[det_agg_some_empty] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), EXPECTED);
        ret = TEST_FAILURE;
    } else {
        // Output: odd tids in order: 1, 3, 5, ..., N-1
        for (int i = 0; i < EXPECTED; ++i) {
            int expected = 2 * i + 1;
            if (d_buf[i] != expected) {
                fprintf(stderr, "[det_agg_some_empty] vec[%d]=%d, expected %d\n",
                        i, d_buf[i], expected);
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf); cudaFree(d_size);
    return ret;
}

// Test 6: variable-count float pipeline; bitwise stability across runs.
static bool run_det_agg_variable_float_once(float* out_buf, uint64_t* out_size_dev) {
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256);
    if (!executor) return false;

    constexpr int N = 128;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) {
            uint64_t tid = ctx.get_task_id();
            // Each leaf pushes (tid % 4) elements, mixed magnitudes.
            uint32_t k = static_cast<uint32_t>(tid % 4u);
            auto* v = ctx.template get_shared_vector<float>(4);
            for (uint32_t j = 0; j < k; ++j) {
                float val = ((tid + j) & 1u)
                    ? (1.0e-6f * static_cast<float>(tid + j))
                    : (1.0e6f  + static_cast<float>(tid + j));
                v->push_back(val);
            }
            return v;
        })
        .transform(CopyFloatVectorOut{out_buf, out_size_dev});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);
    return true;
}

int test_det_agg_variable_float_bitwise_stable() {
    ensure_allocator_initialized();
    constexpr int kRuns = 16;
    // Max possible size: N=128, each tid % 4 in {0,1,2,3}, sum ≈ N*1.5.
    constexpr int kMaxOut = 256;
    float* first;
    float* curr;
    uint64_t* d_size;
    cudaMallocManaged(&first, kMaxOut * sizeof(float));
    cudaMallocManaged(&curr,  kMaxOut * sizeof(float));
    cudaMallocManaged(&d_size, sizeof(uint64_t));

    if (!run_det_agg_variable_float_once(first, d_size)) {
        cudaFree(first); cudaFree(curr); cudaFree(d_size);
        return TEST_FAILURE;
    }
    uint64_t first_size = *d_size;

    int ret = TEST_SUCCESS;
    for (int r = 1; r < kRuns; ++r) {
        if (!run_det_agg_variable_float_once(curr, d_size) || *d_size != first_size) {
            fprintf(stderr, "[det_agg_variable_float_bitwise_stable] run %d size mismatch (%llu vs %llu)\n",
                    r, static_cast<unsigned long long>(*d_size), static_cast<unsigned long long>(first_size));
            ret = TEST_FAILURE;
            break;
        }
        if (std::memcmp(first, curr, first_size * sizeof(float)) != 0) {
            fprintf(stderr, "[det_agg_variable_float_bitwise_stable] run %d byte mismatch\n", r);
            ret = TEST_FAILURE;
            break;
        }
    }
    cudaFree(first); cudaFree(curr); cudaFree(d_size);
    return ret;
}

// ─── Phase 3b Test: recurse with single subtask per body ──────────────────
//
// Chain: for_each(N).recurse(DepthSingleSubtask).deterministic_aggregate(F→int).
//
// Tree shape per FOR_EACH child at depth D: linear chain of D+1 nodes
// (one ctx.subtask per body until depth==0). Each node's body returns its
// `depth` value. The cascade walks slots in (body, subtree) order, so each
// tree contributes [D, D-1, D-2, ..., 0] to the output. The N-fold concat
// is the expected output.
namespace {
struct DepthSingleSubtask {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int depth) const {
        if (depth > 0) {
            ctx.subtask(DepthSingleSubtask{}, depth - 1);
        }
        return depth;
    }
};
struct InjectDepth {
    int depth;
    template<typename Ctx>
    __device__ int operator()(Ctx& /*ctx*/, int /*tid*/) const { return depth; }
};
}  // namespace

int test_det_agg_recurse_single_depth() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 4;
    constexpr int D = 3;
    constexpr int per_tree = D + 1;
    constexpr int TOTAL = N * per_tree;

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, TOTAL * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < TOTAL; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform(InjectDepth{D})
        .recurse(DepthSingleSubtask{})
        .deterministic_aggregate([] __device__ (auto& ctx, int depth) -> int {
            return depth;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(TOTAL)) {
        fprintf(stderr, "[det_agg_recurse_single_depth] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), TOTAL);
        ret = TEST_FAILURE;
    } else {
        // Per tree: [D, D-1, ..., 0]. N-fold concat.
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k <= D; ++k) {
                const int idx = t * per_tree + k;
                const int want = D - k;
                if (d_buf[idx] != want) {
                    fprintf(stderr, "[det_agg_recurse_single_depth] vec[%d]=%d, expected %d (tree=%d, pos=%d)\n",
                            idx, d_buf[idx], want, t, k);
                    ret = TEST_FAILURE;
                    break;
                }
            }
            if (ret != TEST_SUCCESS) break;
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ─── Phase 3b Test: recurse with TWO ctx.subtask calls per body ───────────
//
// Binary-tree recurse: each internal body calls ctx.subtask twice. Exercises
// the AggregateSubtreeChain machinery (two chunks per body cascade).
//
// Tree shape: depth D, fanout 2 per body. Total nodes per tree = 2^(D+1) - 1.
// Each body returns its `depth`. Per-tree concat in (body, subtree) order:
//   T(D) = [D] ++ T(D-1) ++ T(D-1)      (pre-order, two subtrees concatenated)
//   T(0) = [0]
// So T(2) = [2, 1, 0, 0, 1, 0, 0] (7 elements = 2^3 - 1).
namespace {
struct DepthTwoSubtasks {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int depth) const {
        if (depth > 0) {
            ctx.subtask(DepthTwoSubtasks{}, depth - 1);
            ctx.subtask(DepthTwoSubtasks{}, depth - 1);
        }
        return depth;
    }
};

// Recursive host-side computation of expected per-tree concat, for cross-check.
static void expected_binary_tree(int depth, int* out, int& off) {
    out[off++] = depth;
    if (depth > 0) {
        expected_binary_tree(depth - 1, out, off);
        expected_binary_tree(depth - 1, out, off);
    }
}
}  // namespace

int test_det_agg_recurse_binary_depth() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 2;
    constexpr int D = 3;
    constexpr int per_tree = 15;  // 2^(D+1) - 1 = 15 for D=3
    constexpr int TOTAL = N * per_tree;

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, TOTAL * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < TOTAL; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform(InjectDepth{D})
        .recurse(DepthTwoSubtasks{})
        .deterministic_aggregate([] __device__ (auto& ctx, int depth) -> int {
            return depth;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(TOTAL)) {
        fprintf(stderr, "[det_agg_recurse_binary_depth] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), TOTAL);
        ret = TEST_FAILURE;
    } else {
        int per_tree_buf[per_tree];
        int off = 0;
        expected_binary_tree(D, per_tree_buf, off);
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < per_tree; ++k) {
                const int idx = t * per_tree + k;
                if (d_buf[idx] != per_tree_buf[k]) {
                    fprintf(stderr, "[det_agg_recurse_binary_depth] vec[%d]=%d, expected %d (tree=%d, pos=%d)\n",
                            idx, d_buf[idx], per_tree_buf[k], t, k);
                    ret = TEST_FAILURE;
                    break;
                }
            }
            if (ret != TEST_SUCCESS) break;
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ─── Phase 3c Test: nested for_each ───────────────────────────────────────
//
// Chain: for_each(N).for_each(M).deterministic_aggregate(F→int).
//
// Each inner leaf returns its inner tid. Cascade per outer child:
// inner sub-view holds [body0={[0],1}, subtree0=empty, body1={[1],1}, ...,
// body_{M-1}={[M-1],1}, subtree_{M-1}=empty] → concat = [0, 1, ..., M-1].
// Outer view holds [body0=empty, subtree0={inner concat for child 0},
// body1=empty, subtree1={inner concat for child 1}, ...] →
// concat = [0..M-1, 0..M-1, ..., 0..M-1]  (N copies).
int test_det_agg_nested_for_each() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 4;
    constexpr int M = 3;
    constexpr int TOTAL = N * M;

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, TOTAL * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < TOTAL; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(M); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) -> int {
            return static_cast<int>(ctx.get_task_id());
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(TOTAL)) {
        fprintf(stderr, "[det_agg_nested_for_each] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), TOTAL);
        ret = TEST_FAILURE;
    } else {
        for (int o = 0; o < N; ++o) {
            for (int i = 0; i < M; ++i) {
                const int idx = o * M + i;
                if (d_buf[idx] != i) {
                    fprintf(stderr, "[det_agg_nested_for_each] vec[%d]=%d, expected %d (outer=%d, inner=%d)\n",
                            idx, d_buf[idx], i, o, i);
                    ret = TEST_FAILURE;
                    break;
                }
            }
            if (ret != TEST_SUCCESS) break;
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ─── Phase 3d Test: subflow producing single value, outer concat ──────────
// Chain: for_each(N).subflow(inner→constant K).deterministic_aggregate(F→int).
// Each outer child runs an inner subflow returning K = 7. The aggregate
// collects N copies of 7 in slot order.
int test_det_agg_subflow() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 8;
    constexpr int K = 7;

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto inner = flow(executor)
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(K);
        });

    auto outer = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .subflow(inner)
        .deterministic_aggregate([] __device__ (auto& ctx, int v) -> int { return v; })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = outer.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(N)) {
        fprintf(stderr, "[det_agg_subflow] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), N);
        ret = TEST_FAILURE;
    } else {
        for (int i = 0; i < N; ++i) {
            if (d_buf[i] != K) {
                fprintf(stderr, "[det_agg_subflow] vec[%d]=%d, expected %d\n", i, d_buf[i], K);
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ─── Phase 3d Test: while_loop in the middle, then deterministic_aggregate ─
// Chain: for_each(N).transform(tid+1).while_loop(>0, decrement)
//        .deterministic_aggregate. Each child counts down from tid+1 to 0;
// the aggregate collects N copies of 0.
namespace {
struct DetAggGreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int v) const { return v > 0; }
};
struct DetAggDecrementOnce {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const { return wrap(v - 1); }
};
}  // namespace

int test_det_agg_while_loop() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 8;

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto loop_body = flow(executor).transform(DetAggDecrementOnce{});

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .while_loop(DetAggGreaterThanZero{}, loop_body)
        .deterministic_aggregate([] __device__ (auto& ctx, int v) -> int { return v; })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(N)) {
        fprintf(stderr, "[det_agg_while_loop] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), N);
        ret = TEST_FAILURE;
    } else {
        for (int i = 0; i < N; ++i) {
            if (d_buf[i] != 0) {
                fprintf(stderr, "[det_agg_while_loop] vec[%d]=%d, expected 0\n", i, d_buf[i]);
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ─── Phase 3e Test: large-scale recurse, crosses the spawn threshold ──────
//
// Chain: for_each(N=1024).transform(InjectDepth=1).recurse(DepthSingleSubtask).
//        deterministic_aggregate(F→int).
//
// Each tree at depth D=1 contributes [1, 0] (body + single subtask). N=1024
// trees → 2048 total elements. Root cascade builds tagged sub-view pointers
// and submits an AggregateFinalizeTask (TILE=256 threads) that walks the
// tree in parallel and copies data into the result vector.
//
// Expected output: N copies of [1, 0] = [1,0, 1,0, ..., 1,0] (2048 ints).
int test_det_agg_large_scale_recurse() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 65536, 1024, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 1024;
    constexpr int D = 1;
    constexpr int per_tree = D + 1;       // 2 elements per tree
    constexpr int TOTAL = N * per_tree;   // 2048 elements — crosses threshold

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, TOTAL * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < TOTAL; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform(InjectDepth{D})
        .recurse(DepthSingleSubtask{})
        .deterministic_aggregate([] __device__ (auto& ctx, int depth) -> int {
            return depth;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(TOTAL)) {
        fprintf(stderr, "[det_agg_large_scale_recurse] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), TOTAL);
        ret = TEST_FAILURE;
    } else {
        // Per tree: [D, D-1, ..., 0] = [1, 0]. N-fold concat.
        for (int t = 0; t < N && ret == TEST_SUCCESS; ++t) {
            for (int k = 0; k <= D; ++k) {
                const int idx = t * per_tree + k;
                const int want = D - k;
                if (d_buf[idx] != want) {
                    fprintf(stderr, "[det_agg_large_scale_recurse] vec[%d]=%d, expected %d (tree=%d, pos=%d)\n",
                            idx, d_buf[idx], want, t, k);
                    ret = TEST_FAILURE;
                    break;
                }
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// ───────────────────────────────────────────────────────────────────────────
//  Filter + det_aggregate regression tests.
//
//  These exercise the FILTER-inside-the-segment path that no existing
//  det_aggregate test covers. Important for the Phase 1/2 zero-init-skip
//  commits (e96ef24, 9571505): when a leaf is filtered out it never writes
//  its slot, so the slot must still read as the "empty" sentinel. With the
//  optimization, that means the spawn-site MUST keep zero-initing when the
//  segment contains any FILTER. The tests below assert correctness under
//  filter; with the original (unconditional zero-skip) commits they would
//  flag any garbage that leaks through.
// ───────────────────────────────────────────────────────────────────────────

// Phase 1 (stride-1 scalar): for_each(N).filter(tid&1==0).det_agg(tid).
// Filter keeps even tids only. Phase 1's output is `view->slots()[k]` for
// k ∈ [0, N) — exactly N elements. Surviving leaves (even k) write
// `slots[k] = k`. Dropped leaves (odd k) leave slots[k] untouched, so the
// pre-zero in DetAggregateView::allocate must produce slot=0 for those
// positions. Expected output: [0, 0, 2, 0, 4, 0, 6, 0, ...].
int test_det_agg_filter_phase1() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 32;
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .filter([] __device__ (auto& ctx, int) {
            return (ctx.get_task_id() & 1ull) == 0ull;
        })
        .deterministic_aggregate([] __device__ (auto& ctx, int) -> int {
            return static_cast<int>(ctx.get_task_id());
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(N)) {
        fprintf(stderr, "[det_agg_filter_phase1] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), N);
        ret = TEST_FAILURE;
    } else {
        for (int i = 0; i < N; ++i) {
            const int want = (i & 1) ? 0 : i;
            if (d_buf[i] != want) {
                fprintf(stderr, "[det_agg_filter_phase1] vec[%d]=%d, expected %d (filtered=%s)\n",
                        i, d_buf[i], want, (i & 1) ? "true" : "false");
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// Phase 2 (stride-1 vec): for_each(N).filter(tid&1==0).det_agg(LocalVec[k]).
// Filter keeps even tids; surviving leaves emit a single-element vector.
// Tests the FILTER cleanup path that atomicSubs view->pending for filtered
// leaves and dispatches aggregate_phase2_finalize when the count hits 0.
int test_det_agg_filter_phase2_vec() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 32;
    constexpr int EXPECTED = N / 2;
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .filter([] __device__ (auto& ctx, int) {
            return (ctx.get_task_id() & 1ull) == 0ull;
        })
        .deterministic_aggregate([] __device__ (auto& ctx, int) {
            auto* v = ctx.template get_shared_vector<int>(1);
            v->push_back(static_cast<int>(ctx.get_task_id()));
            return v;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(EXPECTED)) {
        fprintf(stderr, "[det_agg_filter_phase2_vec] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), EXPECTED);
        ret = TEST_FAILURE;
    } else {
        for (int i = 0; i < EXPECTED; ++i) {
            const int want = 2 * i;
            if (d_buf[i] != want) {
                fprintf(stderr, "[det_agg_filter_phase2_vec] vec[%d]=%d, expected %d\n",
                        i, d_buf[i], want);
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// Combined Phase 3 stress: nested for_each + filter + recurse + det_agg.
// Chain: for_each(N).for_each(M).filter(IsEven{}).transform(InjectDepth{D})
//         .recurse(...).deterministic_aggregate(F).
//
// Exercises the GENERIC filter-cleanup path: filter is in a different
// fused group than det_aggregate (recurse breaks the group), so the
// cleanup walks the injected chain forward from the filter's position
// using `current_args` as the seed (GetInjectedStartIndex +
// DetermineOriginalArguments). Surviving inner_tid even values run
// the recurse depth chain. Per survivor: [D, D-1, ..., 0]. Total
// surviving = N * M / 2.
int test_det_agg_recurse_filter_nested() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 4;
    constexpr int M = 4;
    constexpr int D = 2;
    constexpr int per_tree = D + 1;
    constexpr int surviving = (N * M) / 2;
    constexpr int TOTAL = surviving * per_tree;

    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, TOTAL * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < TOTAL; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(M); })
        .filter([] __device__ (auto& ctx, int) {
            // Keep even inner tids (M=4 → 2 survivors per outer).
            return (ctx.get_task_id() & 1ull) == 0ull;
        })
        .transform(InjectDepth{D})
        .recurse(DepthSingleSubtask{})
        .deterministic_aggregate([] __device__ (auto& ctx, int depth) -> int {
            return depth;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(TOTAL)) {
        fprintf(stderr, "[det_agg_recurse_filter_nested] size=%llu, expected %d (N=%d M=%d D=%d)\n",
                static_cast<unsigned long long>(*d_size), TOTAL, N, M, D);
        ret = TEST_FAILURE;
    } else {
        for (int s = 0; s < surviving && ret == TEST_SUCCESS; ++s) {
            for (int k = 0; k <= D; ++k) {
                const int idx = s * per_tree + k;
                const int want = D - k;
                if (d_buf[idx] != want) {
                    fprintf(stderr,
                            "[det_agg_recurse_filter_nested] vec[%d]=%d, expected %d (survivor=%d, pos=%d)\n",
                            idx, d_buf[idx], want, s, k);
                    ret = TEST_FAILURE;
                    break;
                }
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}

// Two filters around recurse: for_each(N).filter1.recurse(pass).filter2.det_agg.
// Filter positions exercise BOTH cleanup paths in one test:
//   - filter1 (before recurse) → cross-group cleanup
//   - filter2 (after recurse, same group as det_agg) → same-group cleanup
//
// For N=8:
//   filter1 keeps even tids: 0, 2, 4, 6 survive (4 leaves enter recurse).
//   recurse is passthrough (returns its arg unchanged).
//   filter2 keeps values >= 3: from {0,2,4,6} only 4 and 6 survive.
//   det_agg emits each surviving int.
// Expected output: vec = [4, 6], size = 2.
namespace {
struct PassthroughIntRecurse {
    template<typename Ctx>
    __device__ int operator()(Ctx& /*ctx*/, int v) const { return v; }
};
}  // namespace

int test_det_agg_two_filters_around_recurse() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 8;
    constexpr int EXPECTED = 2;
    int* d_buf;
    uint64_t* d_size;
    cudaMallocManaged(&d_buf, N * sizeof(int));
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    for (int i = 0; i < N; ++i) d_buf[i] = -1;
    *d_size = 0;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()));
        })
        .filter([] __device__ (auto& ctx, int v) {
            // filter1: keep even values (before recurse, cross-group with det_agg)
            return (v & 1) == 0;
        })
        .recurse(PassthroughIntRecurse{})
        .filter([] __device__ (auto& ctx, int v) {
            // filter2: keep v >= 3 (after recurse, same group as det_agg)
            return v >= 3;
        })
        .deterministic_aggregate([] __device__ (auto& ctx, int v) -> int {
            return v;
        })
        .transform(CopyVectorOut{d_buf, d_size});

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    TestExecutor::free_on_device(executor);

    int ret = TEST_SUCCESS;
    if (*d_size != static_cast<uint64_t>(EXPECTED)) {
        fprintf(stderr, "[det_agg_two_filters_around_recurse] size=%llu, expected %d\n",
                static_cast<unsigned long long>(*d_size), EXPECTED);
        ret = TEST_FAILURE;
    } else {
        const int want[EXPECTED] = {4, 6};
        for (int i = 0; i < EXPECTED; ++i) {
            if (d_buf[i] != want[i]) {
                fprintf(stderr, "[det_agg_two_filters_around_recurse] vec[%d]=%d, expected %d\n",
                        i, d_buf[i], want[i]);
                ret = TEST_FAILURE;
                break;
            }
        }
    }
    cudaFree(d_buf);
    cudaFree(d_size);
    return ret;
}
