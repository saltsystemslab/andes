// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "local_vector_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint32_t input) const {
        return DIMS<1>(input);
    }
};

struct GenerateMultiples {
    template<typename Ctx>
    __device__ LocalVector<int> * operator()(Ctx& ctx, int id) const {
        LocalVector<int> * result = ctx.template get_shared_vector<int>(10);
        // Each thread generates id multiples: 0, id, 2*id, 3*id, ...

        auto block = ctx.get_block_team();


        for (int i = 0; i < id; i++) {

            if (block.thread_rank() == 0) result->push_back(i);
            
        }
        return result;
    }
};

struct GeneratePairs {
    template<typename Ctx>
    __device__ LocalVector<CudaTuple<int, int>> * operator()(Ctx& ctx, int id) const {
        LocalVector<CudaTuple<int,int>> * result = ctx.template get_shared_vector<CudaTuple<int, int>>(10);
        // Each thread generates id pairs: (id, 0), (id, 1), (id, 2), ...
        
        auto block = ctx.get_block_team();

        for (int i = 0; i < id; i++) {

            if (block.thread_rank() == 0) result->push_back(wrap(id, i));
        }
        return result;
    }
};

struct GeneratePairsLocal {
    template<typename Ctx>
    __device__ LocalVector<CudaTuple<int, int>> operator()(Ctx& ctx, int id) const {
        LocalVector<CudaTuple<int,int>> result;
        // Each thread generates id pairs: (id, 0), (id, 1), (id, 2), ...
    
        for (int i = 0; i < id; i++) {

            result.push_back(wrap(id, i));
        }
        return result;
    }
};

struct GetVectorSize {
    template<typename Ctx, typename VectorType>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, VectorType* vec) const {
        uint64_t size = vec->size();
        vec->release();
        return wrap(size);
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t input) const {
        return wrap(ctx.get_task_id());
    }
};

// Helper to ensure allocator is initialized
inline __host__ void ensure_allocator_local_vector() {
    static bool allocator_initialized = false;

    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL*1024*1024*1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        allocator_initialized = true;
    }
}

// Test 1: Basic LocalVector with int elements
extern "C" void test_local_vector_basic(int* result, size_t* result_size) {
    ensure_allocator_local_vector();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    // Test: 10 threads, each generates id multiples
    // Thread 0: nothing
    // Thread 1: 0
    // Thread 2: 0, 2
    // Thread 3: 0, 3, 6
    // ...
    // Total elements: 0 + 1 + 2 + 3 + ... + 9 = 45
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .aggregate(GenerateMultiples{})
        .transform(GetVectorSize{});
    
    auto future = test_flow.finalize_with_result().submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t size = future.get();
    *result_size = size;
    *result = (size == 45) ? 1 : 0;
}

// Test 2: LocalVector with CudaTuple<int, int> elements
extern "C" void test_local_vector_tuple_elements(int* result, size_t* result_size) {
    ensure_allocator_local_vector();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    // Test: 10 threads, each generates id pairs
    // Thread 0: nothing
    // Thread 1: (1,0)
    // Thread 2: (2,0), (2,1)
    // Thread 3: (3,0), (3,1), (3,2)
    // ...
    // Total elements: 0 + 1 + 2 + 3 + ... + 9 = 45
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .aggregate(GeneratePairs{})
        .transform(GetVectorSize{});
    
    auto future = test_flow.finalize_with_result().submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t size = future.get();
    *result_size = size;
    *result = (size == 45) ? 1 : 0;
}


// Test 2: LocalVector with CudaTuple<int, int> elements
extern "C" void test_local_vector_block_size(int* result, size_t* result_size) {
    ensure_allocator_local_vector();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    // Test: 10 threads, each generates id pairs
    // Thread 0: nothing
    // Thread 1: (1,0)
    // Thread 2: (2,0), (2,1)
    // Thread 3: (3,0), (3,1), (3,2)
    // ...
    // Total elements: 0 + 1 + 2 + 3 + ... + 9 = 45
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{}).block<64>()
        .aggregate(GeneratePairs{}).block<64>()
        .transform(GetVectorSize{});
    
    auto future = test_flow.finalize_with_result().submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t size = future.get();
    *result_size = size;
    *result = (size == 45) ? 1 : 0;
}


// Test 2: LocalVector with CudaTuple<int, int> elements
extern "C" void test_local_vector_one_thread(int* result, size_t* result_size) {
    ensure_allocator_local_vector();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    // Test: 10 threads, each generates id pairs
    // Thread 0: nothing
    // Thread 1: (1,0)
    // Thread 2: (2,0), (2,1)
    // Thread 3: (3,0), (3,1), (3,2)
    // ...
    // Total elements: 0 + 1 + 2 + 3 + ... + 9 = 45
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .aggregate(GeneratePairsLocal{})
        .transform(GetVectorSize{});
    
    auto future = test_flow.finalize_with_result().submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t size = future.get();
    *result_size = size;
    *result = (size == 45) ? 1 : 0;
}
