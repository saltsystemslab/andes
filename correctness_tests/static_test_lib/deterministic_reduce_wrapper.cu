#include "deterministic_reduce_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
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
        // This TU compiles many FlowTask instantiations whose call graph
        // through process_tasks_kernel's vtable can't be statically bounded
        // (nvlink warns). Reserve generous per-thread stack in both Debug
        // and Release so device-side recursion doesn't trample.
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        initialized = true;
    }
}

// ─── Test 1: int sum ──────────────────────────────────────────────────────
int test_det_reduce_sum_int() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id() + 1));
        })
        .deterministic_reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != 55) {
        fprintf(stderr, "[det_reduce_sum_int] got %d, expected 55\n", value);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 2: bitwise-stable float sum across runs ─────────────────────────
// Each task contributes a value chosen to span a wide dynamic range; with
// non-associative float +, the order in which terms are combined matters.
// deterministic_reduce should produce the *exact same bits* on every run.
static float run_det_float_sum_once() {
    // 4096 children — default pool is too small for that fanout, size up.
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 16384,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256);
    if (!executor) return 0.0f;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(4096); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<float> {
            // Mix small and large magnitudes so the order of summation matters
            // for the low bits of the result.
            uint64_t tid = ctx.get_task_id();
            float v = (tid & 1u) ? (1.0e-6f * static_cast<float>(tid))
                                 : (1.0e6f  + static_cast<float>(tid));
            return wrap(v);
        })
        .deterministic_reduce(sum_reducer<float>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    float r = handle.get();
    TestExecutor::free_on_device(executor);
    return r;
}

int test_det_reduce_float_bitwise_stable() {
    ensure_allocator_initialized();
    constexpr int kRuns = 32;
    float first = run_det_float_sum_once();
    uint32_t first_bits;
    std::memcpy(&first_bits, &first, sizeof(first_bits));
    for (int i = 1; i < kRuns; ++i) {
        float v = run_det_float_sum_once();
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        if (bits != first_bits) {
            fprintf(stderr, "[det_reduce_float_bitwise_stable] run %d: bits=%08x first=%08x\n",
                    i, bits, first_bits);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

// ─── Test 3: associative, non-commutative — affine composition ───────────
// Each task contributes an affine map f_i(x) = a_i*x + b_i. The reducer
// composes them in index order: F = f_{N-1} ∘ ... ∘ f_1 ∘ f_0.
// Composition is associative but not commutative; the answer is sensitive
// to ordering, so a permutation of contributions would change the result.
// We verify the device answer equals a host-computed serial left-fold.
namespace {
struct Affine {
    int32_t a;
    int32_t b;
};

struct AffineIdentity {
    __host__ __device__ Affine operator()() const { return Affine{1, 0}; }
};
struct AffineCombine {
    // combine(lhs, rhs) = rhs ∘ lhs, i.e. first apply lhs, then rhs.
    // (lhs first because the slot fold walks indices left-to-right and we
    // want f_0 to be applied first.)
    __host__ __device__ Affine operator()(Affine lhs, Affine rhs) const {
        // (rhs.a * (lhs.a*x + lhs.b) + rhs.b) = (rhs.a*lhs.a)*x + (rhs.a*lhs.b + rhs.b)
        // Work modulo 2^31-ish via int wraparound to keep the test deterministic.
        Affine out;
        out.a = static_cast<int32_t>(static_cast<int64_t>(rhs.a) * lhs.a);
        out.b = static_cast<int32_t>(static_cast<int64_t>(rhs.a) * lhs.b + rhs.b);
        return out;
    }
};
struct AffineCommit {
    __device__ void operator()(Affine* dst, Affine v) const {
        // Slow CAS-loop atomic — used by the plain reduce path; deterministic
        // reduce never invokes commit() because the fold runs sequentially on
        // the finalizing thread. Kept here to satisfy the reducer-API contract.
        unsigned long long* up = reinterpret_cast<unsigned long long*>(dst);
        unsigned long long assumed, old = *up;
        do {
            assumed = old;
            Affine cur;
            std::memcpy(&cur, &assumed, sizeof(Affine));
            AffineCombine c;
            Affine combined = c(cur, v);
            unsigned long long new_bits;
            std::memcpy(&new_bits, &combined, sizeof(Affine));
            old = atomicCAS(up, assumed, new_bits);
        } while (assumed != old);
    }
};

__host__ __device__ Affine make_affine(int idx) {
    // Choose (a, b) so neither dimension stays constant: a varies, b varies.
    return Affine{ 1 + (idx % 7), idx + 1 };
}
}  // namespace

int test_det_reduce_noncommutative_affine() {
    ensure_allocator_initialized();
    constexpr int N = 64;

    // Host serial left-fold of the same sequence.
    AffineIdentity id{};
    AffineCombine cmb{};
    Affine host_acc = id();
    for (int i = 0; i < N; ++i) host_acc = cmb(host_acc, make_affine(i));

    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto reducer = andes::make_reducer(AffineIdentity{}, AffineCombine{}, AffineCommit{});
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<Affine> {
            int idx = static_cast<int>(ctx.get_task_id());
            return wrap(make_affine(idx));
        })
        .deterministic_reduce(reducer);

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    Affine dev = handle.get();
    TestExecutor::free_on_device(executor);

    if (dev.a != host_acc.a || dev.b != host_acc.b) {
        fprintf(stderr,
                "[det_reduce_noncommutative_affine] got (a=%d, b=%d), expected (a=%d, b=%d)\n",
                dev.a, dev.b, host_acc.a, host_acc.b);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 4: large N ──────────────────────────────────────────────────────
int test_det_reduce_large_n() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/        32,
        /*tasks_per_queue*/ 1000000,
        /*blocks_in_pool*/  10000,
        /*slots_per_block*/ 1024);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 100000;
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<uint64_t> {
            return wrap(static_cast<uint64_t>(1));
        })
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != static_cast<uint64_t>(N)) {
        fprintf(stderr, "[det_reduce_large_n] got %llu, expected %d\n",
                static_cast<unsigned long long>(value), N);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 5: recurse with deterministic_reduce ────────────────────────────
// Binary-tree recurse where each node contributes its current depth value.
// Body: if depth > 0, spawn DIMS<2> subtasks at depth-1; return `depth`.
// Total sum: depth_top * 1 + (depth_top - 1) * 2 + ... + 0 * 2^depth_top.
// = sum_{k=0..D} k * 2^(D-k) where D = depth_top.
namespace {
struct DepthSumRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(DIMS<1>(2), DepthSumRecurse{}, depth - 1);
        }
        return depth;
    }
};
}

int test_det_reduce_recurse_depth_sum() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 5;  // 2^5 = 32 leaves; 2^6 - 1 = 63 nodes total

    // Host expectation: sum_{k=0..D} k * 2^(D-k)
    uint64_t expected = 0;
    for (uint64_t k = 0; k <= D; ++k) {
        uint64_t coef = 1ULL << (D - k);
        expected += k * coef;
    }

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(DepthSumRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_recurse_depth_sum] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 6: nested for_each ──────────────────────────────────────────────
int test_det_reduce_nested_for_each() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<uint64_t> {
            return wrap(static_cast<uint64_t>(1));
        })
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    constexpr uint64_t expected = 10ull * 10ull * 10ull;
    if (value != expected) {
        fprintf(stderr, "[det_reduce_nested_for_each] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 7: recurse with TWO ctx.subtask calls per body ──────────────────
namespace {
struct DepthSumTwoCalls {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            // Canonical binary-tree recurse pattern: two single-thread calls.
            ctx.subtask(DepthSumTwoCalls{}, depth - 1);
            ctx.subtask(DepthSumTwoCalls{}, depth - 1);
        }
        return depth;
    }
};
}

int test_det_reduce_recurse_two_subtask_calls() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 4;  // 2^5 - 1 = 31 nodes total

    // Host expected: same formula as test 5.
    uint64_t expected = 0;
    for (uint64_t k = 0; k <= D; ++k) {
        expected += k * (1ull << (D - k));
    }

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(DepthSumTwoCalls{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_recurse_two_subtask_calls] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 8: depth-12 binary tree leaf counter ────────────────────────────
// Each non-leaf spawns two children; leaves return 1, internal nodes return
// 0. Total contribution = number of leaves = 2^D. Stresses depth+fanout at
// scale (D=12 -> 4096 leaves, ~8K nodes overall).
namespace {
struct LeafCountTreeRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(LeafCountTreeRecurse{}, depth - 1);
            ctx.subtask(LeafCountTreeRecurse{}, depth - 1);
            return 0ull;  // internal nodes contribute identity
        }
        return 1ull;  // leaf contributes 1
    }
};
}

int test_det_reduce_tree_tid_sum() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 12;
    constexpr uint64_t expected = 1ull << D;  // 4096 leaves

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 20, /*tasks_per_queue*/ 1 << 15,
        /*blocks_in_pool*/ 2048, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_tree_tid_sum] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 9: multi-arg recurse with leaf TID summation ────────────────────
// Body takes (depth, base_tid); each leaf returns base_tid. Sum of base_tid
// across 2^D leaves indexed 0..2^D-1 is N*(N-1)/2 with N=2^D. Verifies the
// RECURSE type-tracing fix correctly propagates the body's return type.
namespace {
struct TidTreeRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth, uint64_t base_tid) const {
        if (depth > 0) {
            ctx.subtask(TidTreeRecurse{}, depth - 1, base_tid * 2 + 0);
            ctx.subtask(TidTreeRecurse{}, depth - 1, base_tid * 2 + 1);
            return 0ull;  // internal node contributes identity
        }
        return base_tid;
    }
};
}

int test_det_reduce_recurse_multi_arg_tid_sum() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 10;
    constexpr uint64_t N = 1ull << D;
    constexpr uint64_t expected = N * (N - 1) / 2;

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 18, /*tasks_per_queue*/ 1 << 14,
        /*blocks_in_pool*/ 1024, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(TidTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D, (uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_recurse_multi_arg_tid_sum] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 10: wide fanout (8-way recurse) ─────────────────────────────────
// Body calls ctx.subtask 8 times per recursion. Exercises the SubtreeChain
// path with more than one chunk (CAPACITY=8 → exactly one chunk; beyond 8
// it would allocate a second, but 8 is the boundary).
namespace {
struct EightWayRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            ctx.subtask(EightWayRecurse{}, depth - 1);
            return 0ull;
        }
        return 1ull;
    }
};
}

int test_det_reduce_recurse_wide_fanout() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 3;
    constexpr uint64_t expected = 8ull * 8ull * 8ull;  // 512 leaves

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 1 << 14,
        /*blocks_in_pool*/ 512, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(EightWayRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_recurse_wide_fanout] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 11: deep binary tree (depth 18, 262144 leaves) ──────────────────
int test_det_reduce_tree_deep() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 18;
    constexpr uint64_t expected = 1ull << D;

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 24, /*tasks_per_queue*/ 1 << 18,
        /*blocks_in_pool*/ 8192, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_tree_deep] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 12: depth-20 binary tree (~1M leaves, ~2M nodes) ─────────────────
int test_det_reduce_tree_depth_20() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 20;
    constexpr uint64_t expected = 1ull << D;  // 1,048,576 leaves

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 26, /*tasks_per_queue*/ 1 << 20,
        /*blocks_in_pool*/ 16384, /*slots_per_block*/ 512);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_tree_depth_20] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 13: for_each fans out N independent recurse subtrees ────────────
// flow.for_each(N).recurse(LeafCountTreeRecurse).deterministic_reduce(sum)
// Each of N for_each children runs a depth-D recurse subtree. Each subtree
// produces 2^D leaves contributing 1 each. Total = N * 2^D.
namespace {
struct ForEachDimsConst {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint64_t /*depth*/) const { return DIMS<1>(8); }
};
}

int test_det_reduce_for_each_then_recurse() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 8;
    constexpr uint64_t N = 8;
    constexpr uint64_t expected = N * (1ull << D);  // 8 * 256 = 2048

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 18, /*tasks_per_queue*/ 1 << 14,
        /*blocks_in_pool*/ 1024, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each(ForEachDimsConst{})
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_for_each_then_recurse] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 14: for_each → transform → recurse → deterministic_reduce ───────
// Top for_each fans out N children carrying their logical_tid + depth. A
// transform converts tid into an initial recurse arg. The recurse body
// counts leaves. Verifies the full mixed pipeline.
namespace {
struct ForEachDimsN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint64_t /*n*/) const { return DIMS<1>(4); }
};
struct DepthFromTid {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t /*n*/) const {
        // every child uses the same depth (4) for simplicity
        return wrap(static_cast<uint64_t>(4));
    }
};
}

int test_det_reduce_for_each_transform_recurse() {
    ensure_allocator_initialized();
    constexpr uint64_t N = 4;
    constexpr uint64_t D = 4;
    constexpr uint64_t expected = N * (1ull << D);  // 4 * 16 = 64

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 512, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each(ForEachDimsN{})
        .transform(DepthFromTid{})
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_for_each_transform_recurse] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 15: multi-field struct reducer (min/max/sum/count) ──────────────
// Each leaf k in for_each(N) contributes (v=k+1, v, v, 1) to a record. The
// reducer combines via field-wise min/max/sum/sum. Exercises non-scalar T
// through the entire deterministic_reduce pipeline.
namespace {
struct MinMaxSumCount {
    uint32_t mn;
    uint32_t mx;
    uint32_t sum;
    uint32_t cnt;
};

struct MMSCIdentity {
    __host__ __device__ MinMaxSumCount operator()() const {
        return MinMaxSumCount{UINT32_MAX, 0u, 0u, 0u};
    }
};
struct MMSCCombine {
    __host__ __device__ MinMaxSumCount operator()(MinMaxSumCount a, MinMaxSumCount b) const {
        MinMaxSumCount r;
        r.mn  = (a.mn < b.mn) ? a.mn : b.mn;
        r.mx  = (a.mx > b.mx) ? a.mx : b.mx;
        r.sum = a.sum + b.sum;
        r.cnt = a.cnt + b.cnt;
        return r;
    }
};
struct MMSCCommit {
    // deterministic_reduce never invokes this commit path, but make_reducer
    // requires a commit op — [[maybe_unused]] silences the "declared but never
    // referenced" (#177-D) warning for the uninstantiated operator().
    [[maybe_unused]] __device__ void operator()(MinMaxSumCount* dst, MinMaxSumCount v) const {
        // Slow CAS-loop commit; deterministic_reduce never invokes this path,
        // but the reducer interface requires a commit op.
        unsigned long long* up = reinterpret_cast<unsigned long long*>(dst);
        unsigned long long* up_hi = up + 1;
        // 16-byte struct = 2 uint64s. Use atomicCAS on each half — close
        // enough for non-deterministic-reduce paths; never run in tests.
        MMSCCombine c;
        unsigned long long old_lo = *up, assumed_lo;
        unsigned long long old_hi = *up_hi, assumed_hi;
        do {
            assumed_lo = old_lo;
            assumed_hi = old_hi;
            MinMaxSumCount cur;
            std::memcpy(&cur, dst, sizeof(MinMaxSumCount));
            MinMaxSumCount combined = c(cur, v);
            unsigned long long new_lo, new_hi;
            std::memcpy(&new_lo, &combined, 8);
            std::memcpy(&new_hi, reinterpret_cast<const char*>(&combined) + 8, 8);
            old_lo = atomicCAS(up, assumed_lo, new_lo);
            if (old_lo != assumed_lo) continue;
            old_hi = atomicCAS(up_hi, assumed_hi, new_hi);
        } while (assumed_lo != old_lo || assumed_hi != old_hi);
    }
};
}

int test_det_reduce_minmax_sum_count_struct() {
    ensure_allocator_initialized();
    constexpr uint32_t N = 1000;
    // Expected: each leaf k in 0..N-1 contributes (k+1) once.
    constexpr uint32_t exp_mn = 1;
    constexpr uint32_t exp_mx = N;
    constexpr uint32_t exp_sum = N * (N + 1) / 2;
    constexpr uint32_t exp_cnt = N;

    // MinMaxSumCount is 16B; the deterministic-reduce tile buffer is
    // TILE(256) * sizeof(value_type) = 4096B, which must fit under the executor's
    // dynamic smem (minus the 16B header). The 4KB default (4080 usable) is one
    // header short, so reserve 8KB explicitly for this wide-value-type reduce.
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 256, /*smem_bytes*/ 8192);
    if (!executor) return TEST_FAILURE;

    auto reducer = andes::make_reducer(MMSCIdentity{}, MMSCCombine{}, MMSCCommit{});

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<MinMaxSumCount> {
            uint32_t v = static_cast<uint32_t>(ctx.get_task_id() + 1u);
            return wrap(MinMaxSumCount{v, v, v, 1u});
        })
        .deterministic_reduce(reducer);

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    MinMaxSumCount r = handle.get();
    TestExecutor::free_on_device(executor);

    if (r.mn != exp_mn || r.mx != exp_mx || r.sum != exp_sum || r.cnt != exp_cnt) {
        fprintf(stderr,
                "[det_reduce_minmax_sum_count_struct] got (mn=%u, mx=%u, sum=%u, cnt=%u), expected (mn=%u, mx=%u, sum=%u, cnt=%u)\n",
                r.mn, r.mx, r.sum, r.cnt, exp_mn, exp_mx, exp_sum, exp_cnt);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 16: empty for_each (DIMS<1>(0) with .may_be_empty()) ─────────────
int test_det_reduce_empty_for_each() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 64, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each(for_each_builder([] __device__ (auto& ctx, int) {
            return DIMS<1>(0);  // empty fanout
        }).may_be_empty())
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<uint64_t> { return wrap((uint64_t)1); })
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    // The reducer's accumulator stays at identity since no children contribute.
    // try_get() may return skipped or 0 — we accept either.
    uint64_t value = 0;
    if (handle.is_ready()) {
        value = handle.get();
    } else if (handle.was_skipped()) {
        value = 0;
    } else {
        TestExecutor::free_on_device(executor);
        fprintf(stderr, "[det_reduce_empty_for_each] future neither ready nor skipped\n");
        return TEST_FAILURE;
    }
    TestExecutor::free_on_device(executor);

    if (value != 0u) {
        fprintf(stderr, "[det_reduce_empty_for_each] got %llu, expected 0 (identity)\n",
                static_cast<unsigned long long>(value));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 17: filter rejecting half the children before det_reduce ─────────
// Each child computes its (tid+1). Filter keeps only even values. The reducer
// sees the kept values; the dropped children must still claim their slots so
// the JoinTask fires.
int test_det_reduce_filter_before_reduce() {
    ensure_allocator_initialized();
    constexpr int N = 100;
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1024, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .filter([] __device__ (auto& ctx, int v) { return (v & 1) == 0; })  // keep evens
        .deterministic_reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = handle.get();
    TestExecutor::free_on_device(executor);

    // Evens in 1..100: 2+4+...+100 = 50*51 = 2550.
    constexpr int expected = 2550;
    if (value != expected) {
        fprintf(stderr, "[det_reduce_filter_before_reduce] got %d, expected %d\n", value, expected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 18: carry/readd around deterministic_reduce ──────────────────────
// flow.carry(split).for_each(N).transform(GetTid).deterministic_reduce(sum)
//     .readd().transform(verify_pair)
// After det_reduce, the readd brings back the carried value alongside the
// reduced result. Verifies carry_ptr survives the full det_reduce path.
namespace {
struct CarrySecondPlain {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<CudaTuple<T2>, CudaTuple<T1>> operator()(Ctx& ctx, T1 a, T2 b) const {
        return wrap(wrap(b), wrap(a));
    }
};
struct GenerateTenU64 {
    template<typename Ctx, typename T>
    __device__ DIMS<1> operator()(Ctx& ctx, T /*val*/) const { return DIMS<1>(10); }
};
struct GetTidU64 {
    template<typename Ctx, typename T>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, T /*val*/) const {
        return wrap(static_cast<uint64_t>(ctx.get_task_id()));
    }
};
struct VerifyPairU64 {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, uint64_t reduced, uint64_t carried) const {
        // sum of tids 0..9 = 45; carried second arg from submit(0,100) = 100.
        return wrap((reduced == 45ULL && carried == 100ULL) ? 1 : 0);
    }
};
}

int test_det_reduce_carry_readd_around() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1024, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .carry(CarrySecondPlain{})
        .for_each(GenerateTenU64{})
        .transform(GetTidU64{})
        .deterministic_reduce(sum_reducer<uint64_t>())
        .readd()
        .transform(VerifyPairU64{});

    auto handle = pipeline.finalize_with_result().submit((uint64_t)0, (uint64_t)100);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int success = handle.get();
    TestExecutor::free_on_device(executor);

    if (success != 1) {
        fprintf(stderr, "[det_reduce_carry_readd_around] verify failed\n");
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 19: subflow producing single value, outer det_reduce sums them ──
// flow.for_each(N).subflow(inner_flow).deterministic_reduce(sum)
// The inner flow runs and returns a single value (the constant 7 in this case).
// Outer flow has N children, each runs the subflow, each returns 7. Sum = 7N.
int test_det_reduce_subflow_value_producer() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1024, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 16;
    // Inner flow: simple transform returning 7.
    auto inner = flow(executor)
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> { return wrap(7); });

    auto outer = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .subflow(inner)
        .deterministic_reduce(sum_reducer<int>());

    auto handle = outer.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = handle.get();
    TestExecutor::free_on_device(executor);

    constexpr int expected = N * 7;
    if (value != expected) {
        fprintf(stderr, "[det_reduce_subflow_value_producer] got %d, expected %d\n", value, expected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 20: while_loop inside for_each, then deterministic_reduce ────────
// Each for_each child runs a while_loop that decrements from its tid to 0,
// producing 0 as the final value. det_reduce sums N zeros → 0. Verifies
// while_loop in the middle of the det_reduce pipeline.
namespace {
struct GreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int v) const { return v > 0; }
};
struct DecrementOnce {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const { return wrap(v - 1); }
};
}

int test_det_reduce_while_loop_middle() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1024, 100, 64);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 8;
    auto loop_body = flow(executor).transform(DecrementOnce{});

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .while_loop(GreaterThanZero{}, loop_body)
        .deterministic_reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != 0) {
        fprintf(stderr, "[det_reduce_while_loop_middle] got %d, expected 0\n", value);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 21: many ctx.subtask calls (>8 → forces chunk overflow) ─────────
// 24 ctx.subtask calls per body = 3 SubtreeChunks (8 each). Leaves contribute
// 1 each. Total = 24^D = 24 for D=1.
namespace {
struct ManySubtaskCallsRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            for (int i = 0; i < 24; ++i) {
                ctx.subtask(ManySubtaskCallsRecurse{}, depth - 1);
            }
            return 0ull;
        }
        return 1ull;
    }
};
}

int test_det_reduce_recurse_many_subtask_calls() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 1 << 14,
        /*blocks_in_pool*/ 512, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    constexpr uint64_t D = 2;
    constexpr uint64_t expected = 24ull * 24ull;  // 576 leaves at D=2

    auto pipeline = flow(executor)
        .recurse(ManySubtaskCallsRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_recurse_many_subtask_calls] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 22: filter rejecting a recurse body that spawned subtasks ────────
// Recurse body returns its depth; internal nodes spawn 2 subtasks. Filter
// keeps only leaves (depth==0). Body returns get filtered for non-leaves
// (their depth > 0), but the subtree fold still contributes.
namespace {
struct DepthRecurseFiltered {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(DepthRecurseFiltered{}, depth - 1);
            ctx.subtask(DepthRecurseFiltered{}, depth - 1);
        }
        return depth;
    }
};
}

int test_det_reduce_filter_after_recurse_with_subtasks() {
    ensure_allocator_initialized();
    constexpr uint64_t D = 4;
    // Recurse body produces values 0..D at depth-D..0 respectively. Each
    // depth k has 2^(D-k) nodes. Filter keeps only depth==0 (leaves) =
    // 2^D values of 0. Sum = 0.
    // BUT — the chain-merge cleanup writes identity for filtered bodies AND
    // also folds the subtree contributions of those bodies. So the subtree
    // slot still gets the recursive subtree sum. With filter dropping all
    // non-zero depths, the sum at every level cascades 0 + (sum of children's
    // subtree slots) = 0 + 0 = 0 all the way up.
    constexpr uint64_t expected = 0;

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 512, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(DepthRecurseFiltered{})
        .filter([] __device__ (auto& ctx, uint64_t v) { return v == 0ull; })
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(D);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = 0;
    if (handle.is_ready()) value = handle.get();
    else if (handle.was_skipped()) value = 0;
    else {
        TestExecutor::free_on_device(executor);
        fprintf(stderr, "[det_reduce_filter_after_recurse_with_subtasks] future not finalized\n");
        return TEST_FAILURE;
    }
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[det_reduce_filter_after_recurse_with_subtasks] got %llu, expected %llu\n",
                static_cast<unsigned long long>(value),
                static_cast<unsigned long long>(expected));
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ─── Test 23: nested deterministic_reduce inside a subflow ─────────────────
// Outer flow's for_each spawns N children. Each child runs an INNER subflow
// that itself does for_each(M) + det_reduce. The inner returns its reduced
// value (M for sum-of-ones). Outer det_reduce sums the N inner results = N*M.
int test_det_reduce_nested_det_reduce_in_subflow() {
    ensure_allocator_initialized();
    constexpr int N = 8;
    constexpr int M = 16;
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 512, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    // Inner flow: for_each(M) → contribute 1 each → det_reduce sum.
    auto inner = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(M); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> { return wrap(1); })
        .deterministic_reduce(sum_reducer<int>());

    // Outer flow: for_each(N) → subflow(inner) → det_reduce sum.
    auto outer = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .subflow(inner)
        .deterministic_reduce(sum_reducer<int>());

    auto handle = outer.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = handle.get();
    TestExecutor::free_on_device(executor);

    constexpr int expected = N * M;  // 8 * 16 = 128
    if (value != expected) {
        fprintf(stderr, "[det_reduce_nested_det_reduce_in_subflow] got %d, expected %d\n",
                value, expected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// Stability and performance tests live in det_reduce_stability_wrapper.cu
// and det_reduce_perf_wrapper.cu respectively — kept in separate TUs because
// process_tasks_kernel is instantiated in an anonymous namespace per TU and
// shared memory is budgeted per kernel; adding more pipelines here pushes
// the kernel over nvlink's 48 KiB static-shared limit.

// ─── Test 24: cross-group filter regression (det_reduce) ──────────────────
// Chain: for_each.transform.filter.recurse.det_reduce.
// The recurse holder is non-simple and breaks the fused group, so the
// FILTER lands in an earlier group than DETERMINISTIC_REDUCE:
//   group 0: for_each
//   group 1: transform, filter        ← FILTER here
//   group 2: recurse
//   group 3: det_reduce              ← DET_REDUCE here
//   group 4: extract_reducer_result  ← the JoinTask continuation
//
// The pre-fix code passed `TaskIndex+1` (= 2 = the recurse group) as
// ContinuationIndex to JoinTask, which spawned the EXTRACT continuation
// FlowTask at the wrong group with an incompatible InitialArgsTuple. With
// the fix, ContinuationIndex = GetGroupContainingHolder<det_reduce_idx>::value
// + 1 = 4 = the extract group.
//
// Test details: for_each(N=8) emits tids 0..7. transform converts to int.
// Filter keeps evens (0,2,4,6). Passthrough recurse returns its input.
// Sum = 0 + 2 + 4 + 6 = 12.
namespace {
struct PassthroughRecurse {
    template<typename Ctx>
    __device__ int operator()(Ctx& /*ctx*/, int v) const { return v; }
};
}  // namespace

int test_det_reduce_filter_before_recurse_cross_group() {
    ensure_allocator_initialized();
    constexpr int N = 8;
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 1024,
        /*blocks_in_pool*/ 256, /*slots_per_block*/ 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()));
        })
        .filter([] __device__ (auto& ctx, int v) { return (v & 1) == 0; })  // keep evens
        .recurse(PassthroughRecurse{})
        .deterministic_reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = 0;
    if (handle.is_ready()) value = handle.get();
    else if (handle.was_skipped()) value = 0;
    else {
        TestExecutor::free_on_device(executor);
        fprintf(stderr, "[det_reduce_filter_before_recurse_cross_group] future not finalized\n");
        return TEST_FAILURE;
    }
    TestExecutor::free_on_device(executor);

    constexpr int expected = 0 + 2 + 4 + 6;  // = 12
    if (value != expected) {
        fprintf(stderr, "[det_reduce_filter_before_recurse_cross_group] got %d, expected %d\n",
                value, expected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}
