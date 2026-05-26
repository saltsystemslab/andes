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
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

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
