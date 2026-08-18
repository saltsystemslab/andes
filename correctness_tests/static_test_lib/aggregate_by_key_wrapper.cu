// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "aggregate_by_key_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

inline void ensure_allocator_abk() {
    static bool allocator_initialized = false;

    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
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

        printf("Size of key %u is %u\n", kv.template get<0>(), (uint32_t)kv.template get<1>()->size());
        return wrap((uint32_t)kv.template get<1>()->size());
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
    __host__ __device__ static uint32_t identity() { return 0; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a + b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicAdd(acc, v); }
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
    uint32_t total = result;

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
    uint32_t total = result;

    if (total != expected) {
        fprintf(stderr, "[abk_count_keys] got %u distinct keys, expected %u\n", total, expected);
    }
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

// Large-N values: 2,000,000 items across 64 keys (capacity 128 covers the
// keys, no resize). Exercises heavy per-key ConcurrentVector growth and value
// counting at a scale the other tests (<=1000 values) never reached.
int test_abk_large_n_values() {
    return run_abk_count_values<SetCapacity<128>, SpawnN<2000000>, KeyModN<64>>(2000000);
}

// Large distinct-key count with the table sized to hold the keys (no growth
// needed): 100,000 distinct keys through the operator, versus the prior max of
// ~64. Exercises large-scale insertion, collision handling, and slot iteration.
int test_abk_large_n_keys() {
    return run_abk_count_keys<SetCapacity<262144>, SpawnN<100000>, KeyIsTid_Val1>(100000);
}

// Growth/rehash through the operator: 100,000 distinct keys inserted into a
// table whose initial capacity (set_table_size) is only 1024, forcing
// AggregateHashTable's on-device auto-resize to fire repeatedly. Asserts every
// distinct key survives (all 100000 counted). Regression guard for the former
// key-loss bug where the fixed-capacity table silently dropped keys past ~1127.
int test_abk_large_n_rehash_growth() {
    return run_abk_count_keys<SetCapacity<1024>, SpawnN<100000>, KeyIsTid_Val1>(100000);
}

// ============================================================================
// Tests with arguments passed to aggregate_by_key
// ============================================================================

// Transform produces a value that aggregate_by_key receives as an argument
struct TransformToKeyArg {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx) {
        return wrap((int)ctx.get_task_id());
    }
};

// aggregate_by_key functor that receives an int argument
struct AbkWithIntArg {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int key) {
        return wrap(key % 5, 1);
    }
};

// Test: transform -> aggregate_by_key where the functor takes args
int test_abk_with_args() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    // 50 items, keys = tid % 5, so 5 unique keys, 50 total values
    auto f = flow(executor)
        .set_table_size(SetCapacity<64>{})
        .for_each(SpawnN<50>{})
        .transform(TransformToKeyArg{})
        .aggregate_by_key(AbkWithIntArg{})
        .for_each(SpawnTableCapacity{})
        .transform(PassTableAndTid{})
        .filter(FilterFilled{})
        .transform(CountSlotValues{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 50) ? TEST_SUCCESS : TEST_FAILURE;
}

// Filter that keeps even values — used to place a thread-killing op
// immediately before aggregate_by_key (they fuse into one group).
struct KeepEvenArg {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int key) const { return (key % 2) == 0; }
};

// Regression: a filter fused immediately before aggregate_by_key. abk's
// finalize is a countdown over n_threads_in_task (completed_threads must
// reach the spawned-thread count), but a preceding fused filter makes
// rejected tasks return early before ever reaching the abk handler — so
// the count must still be able to complete or the continuation never
// spawns and the result future never resolves (illegal access on get()).
// 50 spawned, keys = tid, keep even tid -> 25 survivors -> 25 total values.
int test_abk_with_preceding_filter() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto f = flow(executor)
        .set_table_size(SetCapacity<64>{})
        .for_each(SpawnN<50>{})
        .transform(TransformToKeyArg{})
        .filter(KeepEvenArg{})
        .aggregate_by_key(AbkWithIntArg{})
        .for_each(SpawnTableCapacity{})
        .transform(PassTableAndTid{})
        .filter(FilterFilled{})
        .transform(CountSlotValues{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 25) ? TEST_SUCCESS : TEST_FAILURE;
}

// Verify kernel: count filled slots in a terminal-abk result table (runs on
// device against the device-resident hash table the future handed back).
template<typename Table>
static __global__ void count_filled_slots_kernel(Table table, uint32_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t n = 0;
        for (uint64_t i = 0; i < table->capacity; ++i) {
            if (table->is_index_filled(i)) ++n;
        }
        *out = n;
    }
}

// Terminal aggregate_by_key with finalize_with_result(): nothing downstream
// consumes the table, so abk is the last group. The future resolves to the
// AggregateHashTable* (its traced output type). 100 items, keys = tid % 5 ->
// 5 filled slots. Verifies the terminal path both compiles and builds the
// table correctly.
int test_abk_terminal_with_result() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto handle = flow(executor)
        .set_table_size(SetCapacity<128>{})
        .for_each(SpawnN<100>{})
        .aggregate_by_key(KeyModN<5>{})
        .finalize_with_result()
        .submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) { TestExecutor::free_on_device(executor); return TEST_FAILURE; }

    auto table = handle.get();  // AggregateHashTable<int,int>*
    uint32_t* d_out = nullptr;
    cudaMalloc(&d_out, sizeof(uint32_t));
    count_filled_slots_kernel<<<1, 1>>>(table, d_out);
    cudaDeviceSynchronize();
    uint32_t n_keys = 0;
    cudaMemcpy(&n_keys, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    cudaError_t err = cudaGetLastError();
    TestExecutor::free_on_device(executor);
    return (err == cudaSuccess && n_keys == 5) ? TEST_SUCCESS : TEST_FAILURE;
}

// Terminal aggregate_by_key with plain finalize() (no result future): the
// table is built purely for its side effects. Must compile and run clean.
int test_abk_terminal_finalize() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    flow(executor)
        .set_table_size(SetCapacity<128>{})
        .for_each(SpawnN<100>{})
        .aggregate_by_key(KeyModN<5>{})
        .finalize()
        .submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    TestExecutor::free_on_device(executor);
    return (err == cudaSuccess) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Tests with different data types
// ============================================================================

// uint64_t keys
struct AbkUint64Key {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t, int> operator()(Ctx& ctx) {
        return wrap((uint64_t)ctx.get_task_id(), 1);
    }
};

struct SpawnTableCapacityU64 {
    template<typename Ctx, typename Table>
    __device__ DIMS<1> operator()(Ctx& ctx, Table* table) const {
        return DIMS<1>(table->capacity);
    }
};

struct PassTableAndTidU64 {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<Table*, uint32_t> operator()(Ctx& ctx, Table* table) const {
        return wrap(table, (uint32_t)ctx.get_task_id());
    }
};

struct FilterFilledU64 {
    template<typename Ctx, typename Table>
    __device__ bool operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return table->is_index_filled(index);
    }
};

struct CountSlotValuesU64 {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return wrap((uint32_t)table->get_by_index(index).template get<1>()->size());
    }
};

int test_abk_uint64_keys() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto f = flow(executor)
        .set_table_size(SetCapacity<128>{})
        .for_each(SpawnN<20>{})
        .aggregate_by_key(AbkUint64Key{})
        .for_each(SpawnTableCapacityU64{})
        .transform(PassTableAndTidU64{})
        .filter(FilterFilledU64{})
        .transform(CountSlotValuesU64{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 20) ? TEST_SUCCESS : TEST_FAILURE;
}

// float values
struct AbkFloatValue {
    template<typename Ctx>
    __device__ CudaTuple<int, float> operator()(Ctx& ctx) {
        return wrap((int)(ctx.get_task_id() % 4), 1.0f);
    }
};

struct CountSlotValuesFloat {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return wrap((uint32_t)table->get_by_index(index).template get<1>()->size());
    }
};

int test_abk_float_values() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    // 40 items, 4 keys, each gets 10 float values
    auto f = flow(executor)
        .set_table_size(SetCapacity<64>{})
        .for_each(SpawnN<40>{})
        .aggregate_by_key(AbkFloatValue{})
        .for_each(SpawnTableCapacityU64{})
        .transform(PassTableAndTidU64{})
        .filter(FilterFilledU64{})
        .transform(CountSlotValuesFloat{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 40) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Tests with multiple arguments to aggregate_by_key
// ============================================================================

// Transform produces two values that aggregate_by_key receives
struct TransformToTwoArgs {
    template<typename Ctx>
    __device__ CudaTuple<int, float> operator()(Ctx& ctx) {
        return wrap((int)ctx.get_task_id(), (float)(ctx.get_task_id() * 2));
    }
};

// aggregate_by_key functor that receives (int, float) args
struct AbkWithMultiArgs {
    template<typename Ctx>
    __device__ CudaTuple<int, float> operator()(Ctx& ctx, int id, float val) {
        return wrap(id % 3, val);
    }
};

struct CountSlotValuesMulti {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return wrap((uint32_t)table->get_by_index(index).template get<1>()->size());
    }
};

int test_abk_with_multi_args() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    // 30 items, keys = tid % 3, 3 unique keys, 30 total values
    auto f = flow(executor)
        .set_table_size(SetCapacity<64>{})
        .for_each(SpawnN<30>{})
        .transform(TransformToTwoArgs{})
        .aggregate_by_key(AbkWithMultiArgs{})
        .for_each(SpawnTableCapacityU64{})
        .transform(PassTableAndTidU64{})
        .filter(FilterFilledU64{})
        .transform(CountSlotValuesMulti{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 30) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test with uint64_t key + args from transform
// ============================================================================

struct TransformToU64Arg {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx) {
        return wrap((uint64_t)ctx.get_task_id());
    }
};

struct AbkU64KeyWithArg {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t, int> operator()(Ctx& ctx, uint64_t id) {
        return wrap(id % 7, 1);
    }
};

int test_abk_uint64_key_with_args() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    // 70 items, keys = tid % 7, 7 unique keys, 70 total values
    auto f = flow(executor)
        .set_table_size(SetCapacity<128>{})
        .for_each(SpawnN<70>{})
        .transform(TransformToU64Arg{})
        .aggregate_by_key(AbkU64KeyWithArg{})
        .for_each(SpawnTableCapacityU64{})
        .transform(PassTableAndTidU64{})
        .filter(FilterFilledU64{})
        .transform(CountSlotValuesU64{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 70) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Test with CudaTuple value type: key=int, value=CudaTuple<int, float>
// ============================================================================

struct AbkTupleValue {
    template<typename Ctx>
    __device__ CudaTuple<int, CudaTuple<int, float>> operator()(Ctx& ctx) {
        int tid = (int)ctx.get_task_id();
        return wrap(tid % 4, wrap(tid, (float)(tid * 0.5f)));
    }
};

struct CountSlotValuesTuple {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return wrap((uint32_t)table->get_by_index(index).template get<1>()->size());
    }
};

int test_abk_tuple_value_type() {
    ensure_allocator_abk();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    // 40 items, 4 keys, each gets 10 CudaTuple<int,float> values. Total = 40.
    auto f = flow(executor)
        .set_table_size(SetCapacity<64>{})
        .for_each(SpawnN<40>{})
        .aggregate_by_key(AbkTupleValue{})
        .for_each(SpawnTableCapacityU64{})
        .transform(PassTableAndTidU64{})
        .filter(FilterFilledU64{})
        .transform(CountSlotValuesTuple{})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit();
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint32_t total = result;
    TestExecutor::free_on_device(executor);
    return (total == 40) ? TEST_SUCCESS : TEST_FAILURE;
}
