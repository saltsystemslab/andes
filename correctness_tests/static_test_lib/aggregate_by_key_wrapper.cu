#include "aggregate_by_key_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

static bool allocator_initialized = false;
void ensure_allocator_abk() {
    if (!allocator_initialized) {
        andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        allocator_initialized = true;
    }
}

// ============================================================================
// Functors
// ============================================================================

// set_table_size functor: returns DIMS with table capacity
template<uint64_t Capacity>
struct SetCapacity {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx) const { return DIMS<1>(Capacity); }
};

// for_each functor: returns DIMS with number of items to insert
template<uint64_t N>
struct SpawnN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx) const { return DIMS<1>(N); }
};

// For parameterized spawn from table pointer
struct SpawnTableCapacity {
    template<typename Ctx, typename Table>
    __device__ DIMS<1> operator()(Ctx& ctx, Table* table) const {
        return DIMS<1>(table->capacity);
    }
};

// Key = tid, Value = 1
struct KeyIsTid_Val1 {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx) {
        return make_tuple((int)ctx.get_task_id(), 1);
    }
};

// All keys map to 0
struct AllSameKey {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx) {
        return make_tuple(0, 1);
    }
};

// Key = tid % num_buckets, Value = 1
template<int NumBuckets>
struct KeyModN {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx) {
        return make_tuple((int)(ctx.get_task_id() % NumBuckets), 1);
    }
};

// Passes table pointer + tid index downstream
struct PassTableAndTid {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<Table*, uint32_t> operator()(Ctx& ctx, Table* table) const {
        return wrap(table, (uint32_t)ctx.get_task_id());
    }
};

// Filter: keep only filled slots
struct FilterFilled {
    template<typename Ctx, typename Table>
    __device__ bool operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return table->is_index_filled(index);
    }
};

// Count values in a slot's vector
struct CountSlotValues {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        auto kv = table->get_by_index(index);

        printf("Size of key %u is %u\n", kv.template get<0>(), (uint32_t)kv.template get<1>()->get_size());
        return wrap((uint32_t)kv.template get<1>()->get_size());
    }
};

// Count filled slots (returns 1 per filled slot)
struct CountOne {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return wrap((uint32_t)1);
    }
};

struct SumReducerU32 {
    __device__ uint32_t accumulate(uint32_t* acc, uint32_t value) {
        return atomicAdd(acc, value);
    }
    __host__ __device__ static uint32_t get_default() { return 0; }
};

// ============================================================================
// Helper: run a flow that does set_table_size -> for_each -> aggregate_by_key
// then iterates all slots, filters filled, counts values, reduces sum.
// Returns total number of values inserted.
// ============================================================================
template<typename SetSize, typename SpawnItems, typename KeyValFunctor>
int run_abk_count_values(uint32_t expected) {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto f = flow(executor)
        .set_table_size(SetSize{})
        .for_each(SpawnItems{})
        .aggregate_by_key(KeyValFunctor{})
        .for_each(SpawnTableCapacity{})
        .transform(PassTableAndTid{})
        .filter(FilterFilled{})
        .transform(CountSlotValues{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result.template get<0>();

    TestExecutor::free_on_device(executor);
    return (total == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// Helper: count number of filled slots
template<typename SetSize, typename SpawnItems, typename KeyValFunctor>
int run_abk_count_keys(uint32_t expected) {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto f = flow(executor)
        .set_table_size(SetSize{})
        .for_each(SpawnItems{})
        .aggregate_by_key(KeyValFunctor{})
        .for_each(SpawnTableCapacity{})
        .transform(PassTableAndTid{})
        .filter(FilterFilled{})
        .transform(CountOne{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result.template get<0>();

    TestExecutor::free_on_device(executor);
    return (total == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Tests
// ============================================================================

// 10 unique keys (tid 0-9), each with 1 value. Total values = 10.
int test_abk_basic_10_keys() {
    return run_abk_count_values<SetCapacity<100>, SpawnN<10>, KeyIsTid_Val1>(10);
}

// 1 item inserted. 1 unique key, 1 value.
int test_abk_single_key() {
    return run_abk_count_values<SetCapacity<16>, SpawnN<1>, KeyIsTid_Val1>(1);
}

// 100 items all with key=0. 1 unique key, 100 values.
int test_abk_all_same_key() {
    return run_abk_count_values<SetCapacity<128>, SpawnN<100>, AllSameKey>(100);
}

// Large table (1024 slots), only 10 keys inserted. Verify sparse iteration works.
int test_abk_large_table_sparse_keys() {
    return run_abk_count_keys<SetCapacity<1024>, SpawnN<10>, KeyIsTid_Val1>(10);
}

// Fill table to capacity: 64 unique keys in 64-slot table.
int test_abk_max_capacity_filled() {
    return run_abk_count_keys<SetCapacity<64>, SpawnN<64>, KeyIsTid_Val1>(64);
}

// 100 items with 10 distinct keys (tid % 10). Each key gets 10 values. Total = 100.
int test_abk_duplicate_keys_multiple_values() {
    return run_abk_count_values<SetCapacity<128>, SpawnN<100>, KeyModN<10>>(100);
}

// Full pipeline: set_table_size -> for_each -> aggregate_by_key -> iterate -> filter -> count -> reduce
// 50 items, 5 distinct keys, each key gets 10 values. Total = 50.
int test_abk_with_filter_and_reduce() {
    return run_abk_count_values<SetCapacity<64>, SpawnN<50>, KeyModN<5>>(50);
}

// High collision: 1000 items into 3 buckets in a 128-slot table.
// 3 unique keys, total 1000 values.
int test_abk_high_collision() {
    return run_abk_count_values<SetCapacity<128>, SpawnN<1000>, KeyModN<3>>(1000);
}
