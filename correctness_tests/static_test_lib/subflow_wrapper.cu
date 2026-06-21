// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "subflow_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <stdio.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

// Helper to ensure allocator is initialized
static void ensure_subflow_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL*1024*1024*1024, 42);
        
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        
        initialized = true;
    }
}

// Simple operations for testing
struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyByTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x * 2);
    }
};

struct CaptureResult {
    int* result_ptr;
    
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

// Reduce operations
struct SumReducer {
    int sum = 0;
    bool finalized = false;
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&sum, value);
    }
    
    __device__ int get_result() const {
        return sum;
    }
    
    __device__ static int default_value() {
        return 0;
    }
    
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

// Fast-path reducer: static identity/combine/commit (NOT a member operator()).
// This is the reducer *kind* that .reduce() auto-wraps in ReducerWrapper<> and
// that the user's failing autotune example used. Distinct from SumReducer above,
// which is the legacy member-operator()/get_result() form.
struct FastSum {
    using value_type = int;
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* p, int v) { atomicAdd(p, v); }
};

// ── Type-coverage helpers for subflow -> fast-path reduce ──────────────────
// Subflow body transforms that retype the int per-element value (1..10 after
// GetTid) into the reducer's value_type, so the subflow's DeviceFuture carries
// that type into typed_reduce_kernel's combine().
struct ToU64        { template<typename C> __device__ CudaTuple<uint64_t> operator()(C&, int x) const { return wrap((uint64_t)x); } };
struct ToU32        { template<typename C> __device__ CudaTuple<uint32_t> operator()(C&, int x) const { return wrap((uint32_t)x); } };
struct ToFloatHalf  { template<typename C> __device__ CudaTuple<float>    operator()(C&, int x) const { return wrap(0.5f * (float)x); } };

// A non-scalar (struct) value_type: stresses get<0>() pulling a struct out of
// the future and combine()/commit() on it.
struct Vec2 { int a; int b; };
struct MakeVec2 { template<typename C> __device__ CudaTuple<Vec2> operator()(C&, int x) const { return wrap(Vec2{x, 2 * x}); } };
struct Vec2Sum {
    using value_type = Vec2;
    __host__ __device__ static Vec2 identity() { return Vec2{0, 0}; }
    __device__ static Vec2 combine(Vec2 a, Vec2 b) { return Vec2{a.a + b.a, a.b + b.b}; }
    __device__ static void commit(Vec2* p, Vec2 v) { atomicAdd(&p->a, v.a); atomicAdd(&p->b, v.b); }
};

// Multi-arg: the subflow returns TWO values (a CudaTuple<int,int>). Fast-path
// reducers (commit+combine) require a single value_type input, so multi-arg
// fan-in uses a LEGACY reducer — a member operator()(ctx, a, b) + get_result()
// — which runs on the non-fast pipeline (FlowTask::run -> apply_flattened),
// the path that flattens the future's multi-element result into the reducer's
// args. Returns a Vec2 so the result type is a plain struct.
struct MakePair { template<typename C> __device__ CudaTuple<int, int> operator()(C&, int x) const { return wrap(x, 2 * x); } };
struct PairReducerLegacy {
    int sa = 0;
    int sb = 0;
    uint32_t fin = 0;
    template<typename Ctx>
    __device__ int operator()(Ctx&, int a, int b) {
        atomicAdd(&sa, a);
        atomicAdd(&sb, b);
        return 0;  // pre-add value irrelevant; finalize is gated by try_finalize
    }
    __device__ Vec2 get_result() const { return Vec2{sa, sb}; }
    __device__ static Vec2 default_value() { return Vec2{0, 0}; }
    __device__ bool try_finalize() { return atomicCAS(&fin, 0u, 1u) == 0; }
};

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int start) const {
        return DIMS<1>(10);  // Generate 2 items for debugging
    }
};

struct vecFanOut {
    template<typename Ctx, typename vectorType>
    __device__ DIMS<1> operator()(Ctx& ctx, vectorType *vec) const {
        return DIMS<1>(vec->size());  // Generate 10 items
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int start) const {
        return wrap(ctx.get_task_id()+1);
    }
};

// Simple lambda that passes through an int
struct PassThrough {
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

// Simple lambda that passes through an int
struct ReadVector {
    template<typename Context, typename vectorType>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, vectorType * vector) const {
        
        uint64_t tid = ctx.get_task_id();

        return wrap((*vector)[tid].template get<0>());
    }
};


int test_subflow_basic() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Allocate result on device
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    // Create a subflow: x -> x+1 -> x*2
    auto subflow_chain = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyByTwo{});
    
    // Create main flow that uses the subflow
    // Input: 5 -> subflow(5) -> (5+1)*2 = 12 -> capture
    auto main_flow = flow(executor)
        .subflow(subflow_chain)
        .transform(CaptureResult{d_result});
    
    auto finalized_main = main_flow.finalize();
    
    // Submit with input value 5
    finalized_main.submit(5);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Check result
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = (h_result == 12);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_subflow_with_result() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create a subflow: x -> x+1 -> x*2
    auto subflow_chain = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyByTwo{});
    
    // Create main flow that uses the subflow and returns result
    auto main_flow = flow(executor)
        .subflow(subflow_chain);
    
    auto finalized_main = main_flow.finalize_with_result();
    
    // Submit with input value 10
    auto handle = finalized_main.submit(10);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Get result
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 22);  // (10+1)*2 = 22
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_subflow_nested() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Allocate result on device
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    // Create inner subflow: x -> x+1
    auto inner_subflow = flow(executor)
        .transform(AddOne{});
    
    // Create outer subflow: x -> inner(x) -> x*2
    auto outer_subflow = flow(executor)
        .subflow(inner_subflow)
        .transform(MultiplyByTwo{});
    
    // Create main flow
    auto main_flow = flow(executor)
        .subflow(outer_subflow)
        .transform(CaptureResult{d_result});
    
    auto finalized_main = main_flow.finalize();
    
    // Submit with input value 3
    finalized_main.submit(3);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Check result
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = (h_result == 8);  // (3+1)*2 = 8
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_subflow_reduce() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create a subflow with reduce: generate range -> reduce sum
    auto subflow_chain = flow(executor)
        .for_each(GenerateRange{})  // Generate 0-9
        .reduce(SumReducer{});
    
    // Create main flow that uses the subflow
    auto main_flow = flow(executor)
        .subflow(subflow_chain);
    
    auto finalized_main = main_flow.finalize_with_result();
    
    // Submit with start value 0
    auto handle = finalized_main.submit(1);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Get result
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 10);
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}


int test_subflow_complicated() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 15;
    const uint32_t tasks_per_queue = 10000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create a subflow with reduce: generate range -> reduce sum
    auto innermost_flow_chain = flow(executor)
        .for_each(GenerateRange{})  
        .reduce(SumReducer{});

    auto middle_chain = flow(executor)
                    .for_each(GenerateRange{})
                    .transform(GetTid{}) // Generate 1-10
                    .subflow(innermost_flow_chain)
                    .aggregate(PassThrough{});
    
    // Create main flow that uses the subflow
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(middle_chain) //result is 10 vectors of aggregate results
        .for_each(vecFanOut{})
        .transform(ReadVector{})
        .reduce(SumReducer{});

    
    auto finalized_main = main_flow.finalize_with_result();
    
    // Submit with start value 0
    auto handle = finalized_main.submit(1);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Get result
    auto result = handle.get();
    int value = result;

    printf("Value is %d\n", value);
    
    bool success = (value == 5500);

    TestExecutor::free_on_device(executor);

    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// for_each → subflow → reduce: the reduce sits directly downstream of the
// subflow at the *parent* level (distinct from test_subflow_reduce, where the
// reduce lives inside the subflow, and from test_subflow_complicated, where a
// for_each/transform separates the subflow from the reduce). Each of the N
// for_each-spawned threads runs the subflow and produces one value; the parent
// reduce must fan all N subflow results into a single sum.
//
//   for_each(10)            -> spawn logical tids 0..9
//   transform(GetTid)       -> tid+1, i.e. 1..10
//   subflow(transform +1)   -> 2..11   (one subflow per element)
//   reduce(sum)             -> 2+3+...+11 = 65
int test_subflow_then_reduce() {
    ensure_subflow_allocator_initialized();

    const uint32_t n_queues = 15;
    const uint32_t tasks_per_queue = 10000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    // Inner subflow: x -> x+1
    auto subflow_chain = flow(executor)
        .transform(AddOne{});

    // Parent: for_each -> per-thread distinct value -> subflow -> reduce sum
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})   // DIMS<1>(10)
        .transform(GetTid{})         // 1..10
        .subflow(subflow_chain)      // 2..11
        .reduce(SumReducer{});

    auto finalized_main = main_flow.finalize_with_result();
    auto handle = finalized_main.submit(1);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    printf("test_subflow_then_reduce: value=%d, expected=65\n", value);

    bool success = (value == 65);

    TestExecutor::free_on_device(executor);

    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Variant: the subflow itself contains for_each -> reduce, so each parent
// element's subflow takes several rounds and produces a reduced scalar; the
// parent reduce then fans those in.
//   inner:  for_each(10) -> GetTid(1..10) -> reduce(sum) = 55
//   parent: for_each(10) -> subflow(inner) -> reduce(sum) = 10*55 = 550
int test_subflow_then_reduce_nested() {
    ensure_subflow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(20, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(SumReducer{});

    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(inner)
        .reduce(SumReducer{});

    auto finalized_main = main_flow.finalize_with_result();
    auto handle = finalized_main.submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    printf("test_subflow_then_reduce_nested: value=%d, expected=550\n", value);
    bool success = (value == 550);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// The exact shape from the user's failing autotune example: subflow transforms
// and the reduce are all wrapped in op(...).block_range<>(), and the reducer is
// an explicitly-typed ReducerWrapper<FastSum> (not auto-wrapped). Pre-fix this
// failed at compile in typed_reduce_kernel because the fast-path reduce fed the
// subflow's DeviceFuture<int>* straight into combine(int,int).
//   for_each(10) -> subflow(+1, *2) -> reduce(FastSum) = 10 * ((1+1)*2) = 40
int test_subflow_then_reduce_autotune_shape() {
    ensure_subflow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor)
        .transform(op(AddOne{}).block_range<1, 8>())
        .transform(op(MultiplyByTwo{}).block_range<1, 8>());

    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(inner)
        .reduce(op(ReducerWrapper<FastSum>{}).block_range<1, 4>());

    auto finalized_main = main_flow.finalize_with_result();
    auto handle = finalized_main.submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    printf("test_subflow_then_reduce_autotune_shape: value=%d, expected=40\n", value);
    bool success = (value == 40);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Minimal isolation of the user's failing shape: a FAST-PATH reducer
// (static identity/combine/commit, auto-wrapped in ReducerWrapper<>) directly
// downstream of a subflow. The member-operator() reducer variants above all
// compile + pass; this isolates whether the fast-path reducer *kind* is the
// trigger.
//   for_each(10) -> subflow(+1) -> reduce(FastSum) = 10*2 = 20
int test_subflow_then_reduce_fastpath() {
    ensure_subflow_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto subflow_chain = flow(executor).transform(AddOne{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(subflow_chain)
        .reduce(FastSum{});

    auto finalized_main = main_flow.finalize_with_result();
    auto handle = finalized_main.submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    printf("test_subflow_then_reduce_fastpath: value=%d, expected=20\n", value);
    bool success = (value == 20);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// ── Type/form coverage for subflow -> fast-path reduce ────────────────────
// All share the shape: for_each(10) -> GetTid (1..10) -> subflow(retype) ->
// reduce(<canned or struct reducer>). They exercise the DeviceFuture-unwrap
// in typed_reduce_kernel across value_types and reducer forms.

// uint64_t sum via canned LambdaReducer: sum(1..10) = 55.
int test_subflow_reduce_u64_sum() {
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(ToU64{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(inner)
        .reduce(andes::sum_reducer<uint64_t>());

    auto handle = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    printf("test_subflow_reduce_u64_sum: value=%llu, expected=55\n", (unsigned long long)value);
    bool success = (value == 55);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// float sum: sum(0.5 * (1..10)) = 0.5 * 55 = 27.5.
int test_subflow_reduce_float_sum() {
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(ToFloatHalf{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(inner)
        .reduce(andes::sum_reducer<float>());

    auto handle = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    float value = handle.get();
    printf("test_subflow_reduce_float_sum: value=%f, expected=27.5\n", value);
    bool success = (value > 27.49f && value < 27.51f);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// int max via canned max_reducer: max(1..10) = 10.
int test_subflow_reduce_max_int() {
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(PassThrough{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(inner)
        .reduce(andes::max_reducer<int>());

    auto handle = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    printf("test_subflow_reduce_max_int: value=%d, expected=10\n", value);
    bool success = (value == 10);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// uint32_t min via canned min_reducer: min(1..10) = 1.
int test_subflow_reduce_min_u32() {
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(ToU32{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(inner)
        .reduce(andes::min_reducer<uint32_t>());

    auto handle = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint32_t value = handle.get();
    printf("test_subflow_reduce_min_u32: value=%u, expected=1\n", value);
    bool success = (value == 1);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// struct value_type: the future carries a Vec2; combine sums both fields.
//   a = sum(1..10) = 55, b = sum(2*(1..10)) = 110.
int test_subflow_reduce_struct() {
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(MakeVec2{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(inner)
        .reduce(Vec2Sum{});

    auto handle = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    Vec2 value = handle.get();
    printf("test_subflow_reduce_struct: a=%d (exp 55), b=%d (exp 110)\n", value.a, value.b);
    bool success = (value.a == 55 && value.b == 110);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Multi-arg: subflow returns (x, 2x) for x in 1..10; the two-arg legacy reducer
// sums both lanes. lane0 = sum(1..10) = 55, lane1 = sum(2..20) = 110.
int test_subflow_reduce_multiarg() {
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(MakePair{});
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .subflow(inner)
        .reduce(PairReducerLegacy{});

    auto handle = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    Vec2 value = handle.get();
    printf("test_subflow_reduce_multiarg: lane0=%d (exp 55), lane1=%d (exp 110)\n",
           value.a, value.b);
    bool success = (value.a == 55 && value.b == 110);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Bug 4 regression: a for_each-spawned subflow whose internal filter drops
// every task, feeding an aggregate. Pre-fix this aborted mid-kernel with the
// `Holder Queue must drain at least one task when drain is called` assertion
// because the aggregate continuations sat forever waiting on a subflow_future
// no one would ever write. Post-fix: subflow's last task (filter rejecting)
// calls set_skipped() at end-of-chain, the drain cancels the dependent
// aggregate continuations via cancel_chain, the chain terminates cleanly,
// and the user future is finalized at ready=false/was_skipped=true.

struct FanOutN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint32_t, uint32_t n) const {
        return DIMS<1>(n);
    }
};

struct MakeIntPair {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, uint32_t, uint32_t) const {
        return wrap((int)1, (int)1);
    }
};

struct IdentityPairTransform {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        return wrap(a, b);
    }
};

struct DropAllIntPair {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int, int) const {
        return false;
    }
};

struct PassThroughPair {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        return wrap(a, b);
    }
};

struct ExtractAggregateSize {
    template<typename Ctx, typename Vec>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, Vec* v) const {
        return wrap((uint64_t)(v ? v->size() : 0));
    }
};

int test_subflow_filter_drops_all_into_aggregate() {
    ensure_subflow_allocator_initialized();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor)
        .transform(IdentityPairTransform{})
        .filter(DropAllIntPair{});

    auto main_flow = flow(executor)
        .for_each(FanOutN{})
        .transform(MakeIntPair{})
        .subflow(inner)
        .aggregate(PassThroughPair{})
        .transform(ExtractAggregateSize{});

    auto handle = main_flow.finalize_with_result().submit((uint32_t)42, (uint32_t)100);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t size = handle.get();
    bool skipped = handle.was_skipped();
    printf("Subflow filter-drops-all into aggregate: size=%llu (expect 0), was_skipped=%d (expect 1)\n",
           size, (int)skipped);

    TestExecutor::free_on_device(executor);
    return (size == 0ULL && skipped) ? TEST_SUCCESS : TEST_FAILURE;
}

// ── Regression: subflow inner transform at block_size > 1 ──────────────────
// Bug: FlowTask::run's end-of-chain parent_reducer pending_defers decrement
// (task.cuh ~line 1356) wasn't gated on block_id == 0. With block_size > 1
// on the last inner subflow task, every cooperating thread atomicSub'd the
// outer reducer's pending count — once per cooperating thread instead of
// once per logical task — driving the count down by block_size× too much.
// The outer reducer then short-circuited to its identity, returning 0
// instead of the real sum.
//
// All of these run on the FUSED reduce path with block_size > 1 on the
// inner subflow's last transform. They were all silently producing the
// reducer's identity before the gate landed.

namespace subflow_block_regression {

// Distinct functor types so these regression cases don't collide with the
// file-scope AddOne / MultiplyByTwo / FastSum already in this TU. The
// split-compile wrapper extracts each test function into its own .cu, so
// it sees both sets at namespace scope — same-name types become ambiguous.
struct BlockAddOne {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x + 1); }
};
struct BlockMulTwo {
    template<typename C>
    __device__ andes::CudaTuple<int> operator()(C&, int x) const { return andes::wrap(x * 2); }
};
struct BlockFanTen {
    template<typename C>
    __device__ andes::DIMS<1> operator()(C&, int) const { return andes::DIMS<1>(10); }
};
struct BlockFastSum {
    using value_type = int;
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* p, int v) { atomicAdd(p, v); }
};

// One run of the regression matrix. Shape:
//   for_each(10) → subflow(transform BlockAddOne.block<A>
//                          → transform BlockMulTwo.block<B>)
//                → reduce(BlockFastSum)
// Math: 10 × ((input + 1) × 2). For input=1: 10 × 4 = 40.
template<uint32_t A, uint32_t B>
static int run_once(const char* lbl) {
    using namespace andes;
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor)
        .transform(BlockAddOne{}).template block<A>()
        .transform(BlockMulTwo{}).template block<B>();
    auto main_flow = flow(executor)
        .for_each(BlockFanTen{})
        .subflow(inner)
        .reduce(BlockFastSum{});

    auto h = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = h.get();
    printf("subflow block-regression %s A=%u B=%u: value=%d expected=40\n",
           lbl, A, B, value);
    TestExecutor::free_on_device(executor);
    return (value == 40) ? TEST_SUCCESS : TEST_FAILURE;
}

}  // namespace subflow_block_regression

// Single inner transform at block<2>. Smallest possible failing shape
// pre-fix — pre-fix this short-circuited to identity (0).
//
// Math: 10 × (input × 2). For input=1: 10 × 2 = 20.
int test_subflow_block_single_inner_block2() {
    using namespace andes;
    namespace sbr = subflow_block_regression;
    ensure_subflow_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(15, 10000, 100, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto inner = flow(executor).transform(sbr::BlockMulTwo{}).block<2>();
    auto main_flow = flow(executor)
        .for_each(sbr::BlockFanTen{})
        .subflow(inner)
        .reduce(sbr::BlockFastSum{});
    auto h = main_flow.finalize_with_result().submit(1);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int value = h.get();
    printf("test_subflow_block_single_inner_block2: value=%d expected=20\n", value);
    TestExecutor::free_on_device(executor);
    return (value == 20) ? TEST_SUCCESS : TEST_FAILURE;
}

// Two inner transforms, A=1 B=2 — DIFFERENT block sizes ⇒ NOT fused ⇒
// two inner tasks. The LAST inner task (MulTwo) runs at block<2>.
int test_subflow_block_two_inner_last_block2() {
    return subflow_block_regression::run_once<1, 2>("two-inner-last-block2");
}

// Two inner transforms, A=2 B=2 — SAME block sizes ⇒ FUSED into one task
// at block<2>. Different code path than the non-fused case; both must
// gate the parent-reducer decrement.
int test_subflow_block_fused_inner_block2() {
    return subflow_block_regression::run_once<2, 2>("fused-inner-block2");
}

// Higher block sizes — both fused (matching) and not (mismatched). These
// exercise the same gate at progressively larger thread counts.
int test_subflow_block_fused_inner_block4() {
    return subflow_block_regression::run_once<4, 4>("fused-inner-block4");
}
int test_subflow_block_fused_inner_block8() {
    return subflow_block_regression::run_once<8, 8>("fused-inner-block8");
}
int test_subflow_block_two_inner_last_block4() {
    return subflow_block_regression::run_once<1, 4>("two-inner-last-block4");
}
int test_subflow_block_two_inner_first_block4() {
    return subflow_block_regression::run_once<4, 1>("two-inner-first-block4");
}
