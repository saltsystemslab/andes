// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "carry_readd_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

// Functors for basic carry/readd test
struct SplitArgs {
    template<typename Ctx, typename T1, typename T2, typename T3>
    __device__ CudaTuple<CudaTuple<T2, T3>, CudaTuple<T1>> operator()(Ctx& ctx, T1 a, T2 b, T3 c) const {
        return wrap(wrap(b, c), wrap(a));
    }
};

struct AddOne {
    template<typename Ctx, typename T>
    __device__ CudaTuple<T> operator()(Ctx& ctx, T val) const {
        return wrap(val + 1);
    }
};

struct VerifyThreeArgs {
    template<typename Ctx, typename T1, typename T2, typename T3>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T1 a, T2 b, T3 c) const {
        return wrap((a == 11 && b == 20 && c == 30) ? 1 : 0);
    }
};

// Functors for carry with for_each test
struct CarrySecond {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<CudaTuple<T2>, CudaTuple<T1>> operator()(Ctx& ctx, T1 a, T2 b) const {
        return wrap(wrap(b), wrap(a));
    }
};

struct GenerateTwo {
    template<typename Ctx, typename T>
    __device__ DIMS<1> operator()(Ctx& ctx, T val) const {
        return DIMS<1>(2);
    }
};

struct GetTidPlusVal {
    template<typename Ctx, typename T>
    __device__ CudaTuple<T> operator()(Ctx& ctx, T val) const {
        return wrap(val + ctx.get_task_id());
    }
};

struct VerifyForEachResult {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T1 result, T2 carried) const {
        printf("Verifying for_each_result %d, %d\n", result, carried);
        // After for_each with 2 tasks: result should be 10 or 11 (10+0 or 10+1)
        // carried should be 20
        return wrap((result >= 10 && result <= 11 && carried == 20) ? 1 : 0);
    }
};

// Functors for carry with reduce test
struct GenerateTen {
    template<typename Ctx, typename T>
    __device__ DIMS<1> operator()(Ctx& ctx, T val) const {
        return DIMS<1>(10);
    }
};

struct GetTid {
    template<typename Ctx, typename T>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T val) const {
        return wrap(ctx.get_task_id());
    }
};

struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

struct VerifyReduceResult {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T1 sum, T2 carried) const {
        return wrap((sum == 45 && carried == 100) ? 1 : 0);
    }
};

// Functors for multiple carry/readd test
struct CarryLast {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<CudaTuple<T2>, CudaTuple<T1>> operator()(Ctx& ctx, T1 a, T2 b) const {
        return wrap(wrap(b), wrap(a));
    }
};

struct CarryFirst {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<CudaTuple<T1>, CudaTuple<T2>> operator()(Ctx& ctx, T1 a, T2 b) const {
        return wrap(wrap(a), wrap(b));
    }
};

struct MultiplyTwo {
    template<typename Ctx, typename T>
    __device__ CudaTuple<T> operator()(Ctx& ctx, T val) const {
        return wrap(val * 2);
    }
};

struct VerifyFinal {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T1 a, T2 b) const {

        printf("Results: %d %d\n", a, b);
        return wrap((a == 10 && b == 20) ? 1 : 0);
    }
};

// Functors for complex test
struct CarryLastTwo {
    template<typename Ctx, typename T1, typename T2, typename T3>
    __device__ CudaTuple<CudaTuple<T2, T3>, CudaTuple<T1>> operator()(Ctx& ctx, T1 a, T2 b, T3 c) const {
        return wrap(wrap(b, c), wrap(a));
    }
};

struct CarryLastOfThree {
    template<typename Ctx, typename T1, typename T2, typename T3>
    __device__ CudaTuple<CudaTuple<T3>, CudaTuple<T1, T2>> operator()(Ctx& ctx, T1 a, T2 b, T3 c) const {
        return wrap(wrap(c), wrap(a, b));
    }
};

struct GenerateFive {
    template<typename Ctx, typename T>
    __device__ DIMS<1> operator()(Ctx& ctx, T val) const {
        return DIMS<1>(5);
    }
};

struct GenerateThree {
    template<typename Ctx, typename T1, typename T2>
    __device__ DIMS<1> operator()(Ctx& ctx, T1 a, T2 b) const {
        return DIMS<1>(3);
    }
};

struct ComputeProduct {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T1 a, T2 b) const {
        return wrap(a * b * ctx.get_task_id());
    }
};

struct VerifyFinalComplex {
    template<typename Ctx, typename T1, typename T2>
    __device__ CudaTuple<int> operator()(Ctx& ctx, T1 result, T2 c) const {
        printf("Results %d %d\n", result, c);
        bool valid = (result == 0 || result == 200 || result == 400) && c == 30;
        return wrap(valid ? 1 : 0);
    }
};

extern "C" int test_carry_readd_basic() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (executor == nullptr) return 0;
    
    auto test_flow = flow(executor)
        .carry(SplitArgs{})
        .transform(AddOne{})
        .readd()
        .transform(VerifyThreeArgs{});
    
    auto result = test_flow.finalize_with_result().submit(10, 20, 30);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int success = result.get();
    TestExecutor::free_on_device(executor);
    
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return success;
}

extern "C" int test_carry_readd_with_for_each() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (executor == nullptr) return 0;
    
    auto test_flow = flow(executor)
        .carry(CarrySecond{})
        .for_each(GenerateTwo{})
        .transform(GetTidPlusVal{})
        .close()  // Consolidate back to single thread before readd
        .readd()
        .transform(VerifyForEachResult{});
    
    auto result = test_flow.finalize_with_result().submit(10, 20);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int success = result.get();
    TestExecutor::free_on_device(executor);
    
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return success;
}

extern "C" int test_carry_readd_with_reduce() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (executor == nullptr) return 0;
    
    auto test_flow = flow(executor)
        .carry(CarrySecond{})
        .for_each(GenerateTen{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<SumReducer>{})
        .readd()
        .transform(VerifyReduceResult{});
    
    auto result = test_flow.finalize_with_result().submit(0, 100);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int success = result.get();
    TestExecutor::free_on_device(executor);
    
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return success;
}

// Multiple carry/readd: carry1 -> transform -> readd1 -> carry2 -> transform -> readd2
extern "C" int test_multiple_carry_readd() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (executor == nullptr) return 0;
    
    auto test_flow = flow(executor)
        .carry(CarryLast{}) //10
        .transform(MultiplyTwo{}) //20
        .readd() //20,5
        .carry(CarryFirst{}) //5
        .transform(MultiplyTwo{}) //10
        .readd() //10, 20
        .transform(VerifyFinal{});
    
    auto result = test_flow.finalize_with_result().submit(10, 5);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int success = result.get();
    TestExecutor::free_on_device(executor);
    
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return success;
}

// Complex: carry -> for_each -> reduce -> readd -> carry -> for_each -> close -> readd
extern "C" int test_carry_for_each_reduce_readd_carry_for_each_close_readd() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (executor == nullptr) return 0;
    
    auto test_flow = flow(executor)
        .carry(CarryLastTwo{}) //0
        .for_each(GenerateFive{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<SumReducer>{})
        .readd() //10
        .carry(CarryLastOfThree{}) //10, 20
        .for_each(GenerateThree{})
        .transform(ComputeProduct{}) //0, 200, 400
        .close()
        .readd()
        .transform(VerifyFinalComplex{});
    
    auto result = test_flow.finalize_with_result().submit(0, 20, 30);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int success = result.get();
    TestExecutor::free_on_device(executor);
    
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return success;
}
