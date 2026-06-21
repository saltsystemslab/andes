// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "recurse_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;

// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"


inline void ensure_recurse_allocator() {
    static bool recurse_allocator_initialized = false;

    if (!recurse_allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        recurse_allocator_initialized = true;
    }
}

// ---- Functors ----

struct ReturnOneU64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t input) const {
        printf("Converting %lu to 1\n", input);
        return wrap((uint64_t)1);
    }
};

struct SumReduceU64Recurse {
    uint64_t state;
    uint32_t finalized_flag;

    __device__ SumReduceU64Recurse() : state(0), finalized_flag(0) {}

    __device__ static constexpr uint64_t default_value() { return 0; }

    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t value) {
        uint64_t old = atomicAdd((unsigned long long*)&state, (unsigned long long)value);
        return old;
    }

    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }

    __device__ uint64_t get_result() const {
        return state;
    }
};

// Spawns N subtasks where N = input value, each with value 0 (leaf)
struct SpawnNChildren {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t n) const {

        printf("Task spawning %lu children\n", n);
        for (uint64_t i = 0; i < n; i++) {
            ctx.subtask(SpawnNChildren{}, (uint64_t)0);
        }
        return wrap(n);
    }
};

// Test 1: Basic recurse with reduce
// Start with value 5 -> spawns 5 subtasks (each value 0)
// Each task (root + 5 children) passes through transform(ReturnOne) -> reduce
// Total: 1 (root) + 5 (children) = 6
int test_recurse_basic_with_reduce() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnNChildren{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)5);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Recurse basic: result=%llu, expected=6\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 6ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Spawns 2 children each with depth-1 (binary tree)
struct BinaryTreeRecurse {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(BinaryTreeRecurse{}, depth - 1);
            ctx.subtask(BinaryTreeRecurse{}, depth - 1);
        }
        return wrap(depth);
    }
};

// Test 2: Recursive binary tree depth 3
// Total tasks: 1 + 2 + 4 + 8 = 15
int test_recurse_tree_depth3() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(BinaryTreeRecurse{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)3);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Recurse tree depth 3: result=%llu, expected=15\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 15ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// No-op recurse: spawns nothing
struct NoOpRecurse {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t input) const {
        return wrap(input);
    }
};

// Test 3: Recurse with zero subtasks spawned
// Single task, no children. Should still complete and reduce.
int test_recurse_zero_subtasks() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(NoOpRecurse{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)42);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Recurse zero subtasks: result=%llu, expected=1\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 1ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 4: Recurse with close
struct SpawnThreeChildren {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t input) const {
        if (input > 0) {
            ctx.subtask(SpawnThreeChildren{}, (uint64_t)0);
            ctx.subtask(SpawnThreeChildren{}, (uint64_t)0);
            ctx.subtask(SpawnThreeChildren{}, (uint64_t)0);
        }
        return wrap(input);
    }
};

struct DoubleValue {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t value) const {
        return wrap(value * 2);
    }
};

int test_recurse_with_close() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnThreeChildren{})
        .close()
        .transform(DoubleValue{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)1);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    // Close picks an arbitrary winner from the 4 tasks (root + 3 children)
    // All pass through value 0 or 1, doubled -> result is 0 or 2
    printf("Recurse with close: result=%llu (expected 0 or 2)\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 0ULL || result == 2ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 5: Recurse with filter and reduce
struct SpawnTenChildren {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t input) const {
        if (input > 0) {
            for (uint64_t i = 0; i < 10; i++) {
                ctx.subtask(SpawnTenChildren{}, (uint64_t)0);
            }
        }
        return wrap(input);
    }
};

struct IsPositiveFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, uint64_t value) const {
        return value > 0;
    }
};

int test_recurse_with_filter_and_reduce() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnTenChildren{})
        .filter(IsPositiveFilter{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)5);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    // Root passes filter (value=5 > 0), 10 children all have value=0, filtered out
    // Only root contributes 1
    printf("Recurse with filter: result=%llu, expected=1\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 1ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 6: Large fanout recurse
struct SpawnNChildrenLarge {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t n) const {
        for (uint64_t i = 0; i < n; i++) {
            ctx.subtask(SpawnNChildrenLarge{}, (uint64_t)0);
        }
        return wrap(n);
    }
};

int test_recurse_large_fanout() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 100000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnNChildrenLarge{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)1000);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Recurse large fanout: result=%llu, expected=1001\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 1001ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 7: Recurse with kill_task
// Root (value=5) spawns 5 children (value=0) then kills itself
// Children are leaves — they don't kill, so they enqueue downstream (transform+reduce)
// Only 5 children contribute 1 each to reduce
struct SpawnAndKill {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t input) const {
        if (input > 0) {
            for (uint64_t i = 0; i < input; i++) {
                ctx.subtask(SpawnAndKill{}, (uint64_t)0);
            }
            ctx.kill_task();
        }
        return wrap(input);
    }
};

int test_recurse_kill_task() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnAndKill{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)5);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Recurse kill_task: result=%llu, expected=5\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 5ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 8: Recurse with DIMS-based subtask
// Root spawns a single subtask with DIMS<1>(10) — 10 threads run the leaf functor.
// Each of the 10 threads is a leaf (n=0), so no further children.
// Root (1) + 10 children = 11 tasks total, each contributing 1 to reduce.
struct SpawnDimsChildren {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t n) const {
        if (n > 0) {
            ctx.subtask(DIMS<1>(n), SpawnDimsChildren{}, (uint64_t)0);
        }
        return wrap(n);
    }
};

int test_recurse_dims_subtask() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnDimsChildren{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)10);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Recurse DIMS subtask: result=%llu, expected=11\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 11ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 9: Recurse with block<32> — warp-cooperative subtasks
// Uses get_block_team() to verify threads within a block can communicate.
// Each block elects a leader via ballot, leader contributes block_id + 1 to reduce.
// With DIMS(128) and block<32>, we get 4 blocks (tids 0-31, 32-63, 64-95, 96-127).
// Each block's leader contributes 1 to reduce via ReturnOneU64. Total = root(1) + 4 blocks = 5.
struct SpawnBlockChildren {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t n) const {
        // Only block leader spawns subtasks
        if (n > 0 && ctx.get_block_rank() == 0) {
            ctx.subtask(DIMS<1>(n), SpawnBlockChildren{}, (uint64_t)0);
        }

        // Only block rank 0 within each block should survive to continuation
        if (ctx.get_block_rank() != 0) {
            ctx.kill_task();
        }

        return wrap(n);
    }
};

int test_recurse_block() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnBlockChildren{}).block<32>()
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)4);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    // Root: 1 thread (block<32> but single-thread FlowTask), block_rank=0, survives -> 1
    // Child DIMS(4) with block<32>: 4 logical tasks × 32 threads each = 128 total
    // only block_rank=0 in each logical task survives -> 4 contribute 1 each
    // Total: 1 + 4 = 5
    printf("Recurse block<32>: result=%llu, expected=5\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 5ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// Bug 5 regression: filter that drops every recurse-emitted task. Before the
// skip-propagation fix this aborted with "Future not ready - task did not
// complete" because EXTRACT_REDUCER_RESULT never spawned. After the fix the
// host-side finalize sees the future at !ready and marks it was_skipped, so
// handle.get() returns 0 (the zero-init default) and handle.was_skipped()
// returns true.
struct DropAllFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, uint64_t) const {
        return false;
    }
};

int test_recurse_filter_drops_all_to_reduce() {
    ensure_recurse_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto my_flow = flow(executor)
        .recurse(SpawnTenChildren{})
        .filter(DropAllFilter{})
        .transform(ReturnOneU64{})
        .reduce(SumReduceU64Recurse{});

    auto handle = my_flow.finalize_with_result().submit((uint64_t)3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t result = handle.get();
    bool skipped = handle.was_skipped();
    printf("Recurse filter-drops-all: result=%llu (expect 0), was_skipped=%d (expect 1)\n",
           result, (int)skipped);

    TestExecutor::free_on_device(executor);

    return (result == 0ULL && skipped) ? TEST_SUCCESS : TEST_FAILURE;
}
