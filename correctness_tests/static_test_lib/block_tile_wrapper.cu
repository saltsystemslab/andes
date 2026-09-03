// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "block_tile_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

using TestExecutor = andes::Executor<andes::GpuTaskBase*>;


inline void ensure_block_tile_allocator() {
    static bool block_tile_allocator_initialized = false;

    if (!block_tile_allocator_initialized) {
        printf("Block/Tile: Initializing GPU log and allocator...\n");
        // Removed - using andes_assert now
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("Block/Tile: ERROR during init: %s\n", cudaGetErrorString(err));
        }
        
        block_tile_allocator_initialized = true;
        printf("Block/Tile: Initialized\n");
    }
}

// Test operation that uses block_id
struct BlockAwareOp {
    int* output;
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        // This is the flow's first (seed) op — there is no for_each coordinate,
        // so it operates on the block rank, not get_task_id().
        uint32_t block_id = ctx.get_block_rank();

        printf("BlockAwareOp: block_id=%u, input=%d, writing to output[%u]\n",
               block_id, input, block_id);

        // Write to output: each block writes input + block_id
        output[block_id] = input + (int)block_id;

        return wrap(input);
    }
};

int test_block_size_4() {
    printf("\n=== Testing Block Size 4 ===\n");
    
    ensure_block_tile_allocator();
    
    // Create executor with 3 queues to support up to 4 threads (queue 0=1, queue 1=2, queue 2=4)
    TestExecutor* executor = TestExecutor::generate_on_device(3, 128, 1024, 64);
    
    // Allocate output array for 4 blocks
    int* d_output;
    cudaMalloc(&d_output, 4 * sizeof(int));
    cudaMemset(d_output, 0, 4 * sizeof(int));
    
    // Create flow with block size = 4
    auto test_flow = flow(executor)
        .transform(op(BlockAwareOp{d_output}).block<4>());
    
    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(10);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_output[4];
    cudaMemcpy(h_output, d_output, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Results:\n");
    bool success = true;
    for (int block = 0; block < 4; block++) {
        int expected = 10 + block;
        int actual = h_output[block];
        printf("  block=%d: %d (expected %d) %s\n", 
               block, actual, expected, actual == expected ? "✓" : "✗");
        if (actual != expected) success = false;
    }
    
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_block_size_16() {
    printf("\n=== Testing Block Size 16 ===\n");
    
    ensure_block_tile_allocator();
    
    TestExecutor* executor = TestExecutor::generate_on_device(5, 128, 1024, 64);
    
    int* d_output;
    cudaMalloc(&d_output, 16 * sizeof(int));
    cudaMemset(d_output, 0, 16 * sizeof(int));
    
    auto test_flow = flow(executor)
        .transform(op(BlockAwareOp{d_output}).block<16>());
    
    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(100);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_output[16];
    cudaMemcpy(h_output, d_output, 16 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Results (sampling):\n");
    bool success = true;
    for (int block = 0; block < 16; block++) {
        int expected = 100 + block;
        int actual = h_output[block];
        if (block < 4 || block >= 12) {
            printf("  block=%d: %d (expected %d) %s\n", 
                   block, actual, expected, actual == expected ? "✓" : "✗");
        }
        if (actual != expected) success = false;
    }
    
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_block_size_256() {
    printf("\n=== Testing Block Size 256 ===\n");
    
    ensure_block_tile_allocator();
    
    TestExecutor* executor = TestExecutor::generate_on_device(9, 128, 1024, 64);
    
    int* d_output;
    cudaMalloc(&d_output, 256 * sizeof(int));
    cudaMemset(d_output, 0, 256 * sizeof(int));
    
    auto test_flow = flow(executor)
        .transform(op(BlockAwareOp{d_output}).block<256>());
    
    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(1000);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_output[256];
    cudaMemcpy(h_output, d_output, 256 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Results (sampling):\n");
    bool success = true;
    for (int block = 0; block < 256; block++) {
        int expected = 1000 + block;
        int actual = h_output[block];
        if (block < 4 || block >= 252) {
            printf("  block=%d: %d (expected %d) %s\n", 
                   block, actual, expected, actual == expected ? "✓" : "✗");
        }
        if (actual != expected) success = false;
    }
    
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        return wrap(input + 1);
    }
};

struct MultiplyByBlockId {
    int* output;
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        uint32_t block_id = ctx.get_block_rank();
        int result = input * (block_id + 1);
        output[block_id] = result;
        return wrap(result);
    }
};

int test_fusion_same_block_size() {
    printf("\n=== Testing Fusion with Same Block Size ===\n");
    
    ensure_block_tile_allocator();
    
    TestExecutor* executor = TestExecutor::generate_on_device(4, 128, 1024, 64);
    
    int* d_output;
    cudaMalloc(&d_output, 8 * sizeof(int));
    cudaMemset(d_output, 0, 8 * sizeof(int));
    
    // Two operations with block=8 should fuse together
    auto test_flow = flow(executor)
        .transform(op(AddOne{}).block<8>())
        .transform(op(MultiplyByBlockId{d_output}).block<8>());
    
    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(10);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_output[8];
    cudaMemcpy(h_output, d_output, 8 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Results (should be (10+1)*(block_id+1)):\n");
    bool success = true;
    for (int block = 0; block < 8; block++) {
        int expected = 11 * (block + 1);
        int actual = h_output[block];
        printf("  block=%d: %d (expected %d) %s\n", 
               block, actual, expected, actual == expected ? "✓" : "✗");
        if (actual != expected) success = false;
    }
    
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}


// Test block team coordination
struct BlockTeamSum {
    int* results;
    
    __host__ __device__ BlockTeamSum(int* r) : results(r) {}
    
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int value) const {
        auto team = ctx.get_block_team();
        int sum = cooperative_groups::reduce(team, value, cooperative_groups::plus<int>());
        
        // Use task ID (from for_each) as index, not block_id
        if (team.thread_rank() == 0 && results) {
            results[ctx.get_task_id()] = sum;
        }
        
        return wrap(sum);
    }
};

struct SpawnFour {
    template<typename Ctx>
    __device__ auto operator()(Ctx& ctx, int input) const {
        return DIMS<1>(4);
    }
};

struct GetValue {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int input) const {
        return wrap(input);
    }
};

int test_block_team_sum() {
    printf("\n=== Testing Block Team Sum ===\n");
    
    ensure_block_tile_allocator();
    
    TestExecutor* executor = TestExecutor::generate_on_device(8, 128, 1024, 64);
    
    int* d_results;
    cudaMalloc(&d_results, 4 * sizeof(int));
    cudaMemset(d_results, 0, 4 * sizeof(int));
    
    
    auto test_flow = flow(executor)
        .for_each(SpawnFour{})
        .transform(GetValue{}).block<4>()
        .transform(BlockTeamSum{d_results}).block<4>();
    
    auto finalized = test_flow.finalize();
    finalized.submit(10);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_results[4];
    cudaMemcpy(h_results, d_results, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Block team sum (4 tasks × block_size=4, value=10 per thread):\n");
    bool success = true;
    for (int i = 0; i < 4; i++) {
        int expected = 40;  // 4 threads * 10
        printf("  Block %d: %d (expected %d) %s\n", i, h_results[i], expected, 
               h_results[i] == expected ? "✓" : "✗");
        if (h_results[i] != expected) success = false;
    }
    
    cudaFree(d_results);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Test tile team coordination — exercises ctx.get_tile_team<N>() against the
// current block team. With block<4>, get_tile_team<2>() partitions each
// 4-thread block into two 2-thread tiles; cg::reduce + meta_group_rank()
// give a per-tile result.
struct TileTeamMax {
    int* results;

    __host__ __device__ TileTeamMax(int* r) : results(r) {}

    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int value) const {
        auto team = ctx.template get_tile_team<2>();
        int max_val = cooperative_groups::reduce(team, value, cooperative_groups::greater<int>());

        if (team.thread_rank() == 0 && results) {
            uint32_t tile_in_block = team.meta_group_rank();
            uint32_t idx = ctx.get_task_id() * 2 + tile_in_block;
            results[idx] = max_val;
        }

        return wrap(max_val);
    }
};

int test_tile_team_max() {
    printf("\n=== Testing Tile Team Max ===\n");

    ensure_block_tile_allocator();

    TestExecutor* executor = TestExecutor::generate_on_device(8, 128, 1024, 64);

    int* d_results;
    cudaMalloc(&d_results, 8 * sizeof(int));  // 4 blocks * 2 tiles
    cudaMemset(d_results, 0, 8 * sizeof(int));

    auto test_flow = flow(executor)
        .for_each(SpawnFour{})
        .transform(GetValue{}).block<4>()
        .transform(TileTeamMax{d_results}).block<4>();

    auto finalized = test_flow.finalize();
    finalized.submit(20);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_results[8];
    cudaMemcpy(h_results, d_results, 8 * sizeof(int), cudaMemcpyDeviceToHost);

    printf("Tile team max (4 tasks × block_size=4, ctx.get_tile_team<2>(), value=20 per thread):\n");
    bool success = true;
    for (int i = 0; i < 8; i++) {
        int expected = 20;  // All threads have same value
        printf("  Tile %d: %d (expected %d) %s\n", i, h_results[i], expected,
               h_results[i] == expected ? "OK" : "MISMATCH");
        if (h_results[i] != expected) success = false;
    }

    cudaFree(d_results);
    TestExecutor::free_on_device(executor);

    return success ? TEST_SUCCESS : TEST_FAILURE;
}
