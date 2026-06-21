// ANDES_SPLIT_OK — see scripts/make_wrapper_split_safe.py.
// Manual conversion notes:
//   * helper __global__ kernels marked `static` for internal linkage
//   * ensure_frontier_allocator() made `inline` with a function-local static
//   * shared device counters use `inline __device__` (C++17 inline variables)
//     so every per-test TU sees the same storage — required because the
//     `cudaMemcpyFromSymbol` call in read_counter()/read_max_round() needs
//     the symbol registered with the runtime, and `static __device__`
//     prevents that registration across TUs.

#include "frontier_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

inline void ensure_frontier_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

static TestExecutor* make_executor() {
    return TestExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024, 128);
}

// ============================================================================
// Shared device state for tests that need it
// ============================================================================
inline __device__ uint64_t d_counter = 0;
inline __device__ uint32_t d_max_round = 0;

static __global__ void reset_counters() {
    d_counter = 0;
    d_max_round = 0;
}

// ============================================================================
// Functors
// ============================================================================

// Capacity: fixed size
struct FixedCapacity {
    uint32_t cap;
    __device__ uint32_t operator()(uint32_t value) { return cap; }
};

struct FixedCapacity2 {
    uint32_t cap;
    __device__ uint32_t operator()(uint32_t value, uint32_t round) { return cap; }
};

// Each entry increments counter, spawns N children with value-1 if value > 0
struct FanOutFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t value) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        if (value > 0) {
            for (uint32_t i = 0; i < value; i++) {
                ctx.spawn((uint32_t)0);
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

// No children — just count
struct LeafFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t value) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        ctx.kill_task();
        return wrap();
    }
};

// Single chain: spawn one child with value-1 until value == 0
struct ChainFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t value, uint32_t round) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        atomicMax(&d_max_round, round);
        if (value > 0) {
            ctx.spawn(value - 1, round + 1);
        }
        ctx.kill_task();
        return wrap();
    }
};

// Large fan-out: spawn N children
struct LargeFanOutFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n_children) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        if (n_children > 0) {
            uint32_t base = ctx.reserve(n_children);
            for (uint32_t i = 0; i < n_children; i++) {
                ctx.write(base + i, (uint32_t)0);
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

// Binary tree: each node spawns 2 children with depth-1
struct BinaryTreeFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth, uint32_t round) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        atomicMax(&d_max_round, round);
        if (depth > 0) {
            ctx.spawn(depth - 1, round + 1);
            ctx.spawn(depth - 1, round + 1);
        }
        ctx.kill_task();
        return wrap();
    }
};

// Graph-in-args: passes a struct alongside scalars
struct BigStruct {
    uint64_t a, b, c, d;
};

struct GraphArgsFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, BigStruct s, uint32_t value) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        if (value > 0) {
            for (uint32_t i = 0; i < value; i++) {
                ctx.spawn(s, (uint32_t)0);
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

struct GraphArgsCapacity {
    __device__ uint32_t operator()(BigStruct s, uint32_t value) { return 1024; }
};

// Reserve+write with multiple children per claimed item
struct ReserveWriteFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n_children) {
        atomicAdd((unsigned long long*)&d_counter, 1ULL);
        if (n_children > 0) {
            uint32_t base = ctx.reserve(n_children);
            for (uint32_t i = 0; i < n_children; i++) {
                ctx.write(base + i, (uint32_t)0);
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

// Frontier that produces a value for reduce continuation
struct ProduceValueFunctor {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t value) {
        if (value > 0) {
            for (uint32_t i = 0; i < value; i++) {
                ctx.spawn((uint32_t)0);
            }
        }
        return wrap((uint64_t)1);
    }
};

struct SumReduceU64 {
    uint64_t state;
    uint32_t finalized_flag;
    __device__ SumReduceU64() : state(0), finalized_flag(0) {}
    __device__ static constexpr uint64_t default_value() { return 0; }
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t value) {
        return atomicAdd((unsigned long long*)&state, (unsigned long long)value);
    }
    __device__ bool try_finalize() { return atomicCAS(&finalized_flag, 0u, 1u) == 0; }
    __device__ uint64_t get_result() const { return state; }
};

// Block-cooperative functor: block leader increments counter
struct BlockFunctor {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t value) {
        if (ctx.get_block_rank() == 0) {
            atomicAdd((unsigned long long*)&d_counter, 1ULL);
            for (uint32_t i = 0; i < value; i++) {
                ctx.spawn((uint32_t)0);
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

// ============================================================================
// Helper to read device counters
// ============================================================================
static uint64_t read_counter() {
    uint64_t val;
    cudaMemcpyFromSymbol(&val, d_counter, sizeof(uint64_t));
    return val;
}

static uint32_t read_max_round() {
    uint32_t val;
    cudaMemcpyFromSymbol(&val, d_max_round, sizeof(uint32_t));
    return val;
}

// ============================================================================
// Tests
// ============================================================================

// Test 1: Seed with value=5, spawns 5 children (value=0), total 6 entries processed
int test_frontier_basic_sum() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(FanOutFunctor{}, FixedCapacity{1024})
        .finalize();
    f.submit((uint32_t)5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    printf("frontier_basic_sum: count=%llu, expected=6\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 6) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 2: No children spawned — frontier drains after 1 entry
int test_frontier_no_children() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(LeafFunctor{}, FixedCapacity{1024})
        .finalize();
    f.submit((uint32_t)42);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    printf("frontier_no_children: count=%llu, expected=1\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 1) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 3: Linear chain of 100 rounds
int test_frontier_single_chain() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(ChainFunctor{}, FixedCapacity2{1024})
        .finalize();
    f.submit((uint32_t)100, (uint32_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    uint32_t max_round = read_max_round();
    printf("frontier_single_chain: count=%llu, expected=101, max_round=%u, expected=100\n", count, max_round);
    TestExecutor::free_on_device(executor);
    return (count == 101 && max_round == 100) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 4: One seed spawns 10000 children
int test_frontier_large_fanout() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(LargeFanOutFunctor{}, FixedCapacity{100000})
        .finalize();
    f.submit((uint32_t)10000);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    printf("frontier_large_fanout: count=%llu, expected=10001\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 10001) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 5: Binary tree depth 4 → 1+2+4+8+16 = 31 nodes
int test_frontier_multi_round() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(BinaryTreeFunctor{}, FixedCapacity2{1024})
        .finalize();
    f.submit((uint32_t)4, (uint32_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    uint32_t max_round = read_max_round();
    printf("frontier_multi_round: count=%llu, expected=31, max_round=%u, expected=4\n", count, max_round);
    TestExecutor::free_on_device(executor);
    return (count == 31 && max_round == 4) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 6: Large struct in args
int test_frontier_graph_in_args() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(GraphArgsFunctor{}, GraphArgsCapacity{})
        .finalize();
    BigStruct s{3, 0, 0, 0};
    f.submit(s, (uint32_t)5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    // Root spawns 5 children, total 6 entries
    printf("frontier_graph_in_args: count=%llu, expected=6\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 6) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 7: Reserve + write batched pattern
int test_frontier_reserve_write() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(ReserveWriteFunctor{}, FixedCapacity{100000})
        .finalize();
    f.submit((uint32_t)1000);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    printf("frontier_reserve_write: count=%llu, expected=1001\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 1001) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 8: Frontier with reduce continuation
// NOT YET SUPPORTED — frontier kill_task prevents continuation.
// This test verifies frontier drains correctly even with a reduce after it.
// For now, we just test that it doesn't crash.
int test_frontier_with_reduce() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    // frontier always kills, so reduce never gets input — result should be default (0)
    auto f = flow(executor)
        .frontier(FanOutFunctor{}, FixedCapacity{1024})
        .finalize();
    f.submit((uint32_t)3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    // 1 root + 3 children = 4
    printf("frontier_with_reduce: count=%llu, expected=4\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 4) ? TEST_SUCCESS : TEST_FAILURE;
}

// Test 9: Block-cooperative frontier with block<32>
int test_frontier_block() {
    ensure_frontier_allocator();
    auto* executor = make_executor();
    reset_counters<<<1,1>>>();
    cudaDeviceSynchronize();

    auto f = flow(executor)
        .frontier(BlockFunctor{}, FixedCapacity{1024}).block<32>()
        .finalize();
    f.submit((uint32_t)3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t count = read_counter();
    // Root: block_rank==0 increments (1), spawns 3 children
    // Each child: block_rank==0 increments (1), value=0 so no spawn
    // Total: 4
    printf("frontier_block: count=%llu, expected=4\n", count);
    TestExecutor::free_on_device(executor);
    return (count == 4) ? TEST_SUCCESS : TEST_FAILURE;
}

// Frontier functor that spawns children AND produces values for continuation.
// Root (value=3) spawns 3 children (value=0), all return 1 to reduce.
// Total reduce result: 4 (1 root + 3 children, each contributing 1).
struct SpawnAndProduceFunctor {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t value) {
        if (value > 0) {
            for (uint32_t i = 0; i < value; i++) {
                ctx.spawn((uint32_t)0);
            }
        }
        // Don't kill — return value flows to reduce
        return wrap((uint64_t)1);
    }
};

struct SumReduceU64Frontier {
    uint64_t state;
    uint32_t finalized_flag;
    __device__ SumReduceU64Frontier() : state(0), finalized_flag(0) {}
    __device__ static constexpr uint64_t default_value() { return 0; }
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t value) {
        return atomicAdd((unsigned long long*)&state, (unsigned long long)value);
    }
    __device__ bool try_finalize() { return atomicCAS(&finalized_flag, 0u, 1u) == 0; }
    __device__ uint64_t get_result() const { return state; }
};

int test_frontier_continuation_reduce() {
    ensure_frontier_allocator();
    auto* executor = make_executor();

    auto f = flow(executor)
        .frontier(SpawnAndProduceFunctor{}, FixedCapacity{1024})
        .reduce(SumReduceU64Frontier{})
        .finalize_with_result();

    auto handle = f.submit((uint32_t)3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    // Root (1) + 3 children (1 each) = 4
    printf("frontier_continuation_reduce: result=%llu, expected=4\n", result);
    TestExecutor::free_on_device(executor);
    return (result == 4) ? TEST_SUCCESS : TEST_FAILURE;
}
