// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "concurrent_vector_wrapper.h"
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/andes_assert.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/utils/andes_assert.cuh>
#include <gpu_error/log.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

using namespace andes;


inline void ensure_cv_allocator() {
    static bool cv_allocator_initialized = false;

    if (!cv_allocator_initialized) {
        printf("ConcurrentVector: Initializing allocator...\n");
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        // Removed - using andes_assert now
        cudaDeviceSynchronize();
        cv_allocator_initialized = true;
        printf("ConcurrentVector: Initialized\n");
    }
}

template<typename VecType>
static __global__ void init_vector_kernel(VecType* vec) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        vec->init();
    }
}

template<typename VecType>
static __global__ void single_thread_insert_kernel(VecType* vec, int* results, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < n; i++) {
            uint64_t idx = vec->push_back(i * 10);
            results[i] = (idx == i) ? 1 : 0;
        }
    }
}

template<typename VecType>
static __global__ void multi_thread_insert_kernel(VecType* vec, int n_per_thread) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int i = 0; i < n_per_thread; i++) {

        uint64_t written_position = vec->push_back(tid);

        auto read = (*vec)[written_position];

        andes_assert(read == tid, "Bad read of position ", written_position, " by thread ", tid, " result is ", read, "\n");
    }
}

template<typename VecType>
static __global__ void read_vector_kernel(VecType* vec, int* output, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        output[tid] = (*vec)[tid];
    }
}

int test_concurrent_vector_single_thread() {
    printf("\n=== Testing ConcurrentVector Single Thread ===\n");
    
    ensure_cv_allocator();
    
    ConcurrentVector<int>* d_vec;
    cudaMalloc(&d_vec, sizeof(ConcurrentVector<int>));
    
    init_vector_kernel<<<1, 1>>>(d_vec);
    cudaDeviceSynchronize();
    
    const int n = 10;
    int* d_results;
    cudaMalloc(&d_results, n * sizeof(int));
    
    single_thread_insert_kernel<<<1, 1>>>(d_vec, d_results, n);
    cudaDeviceSynchronize();
    
    int h_results[n];
    cudaMemcpy(h_results, d_results, n * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Insert results:\n");
    bool success = true;
    for (int i = 0; i < n; i++) {
        printf("  Item %d: %s\n", i, h_results[i] ? "✓" : "✗");
        if (!h_results[i]) success = false;
    }
    
    // Read back values
    int* d_output;
    cudaMalloc(&d_output, n * sizeof(int));
    read_vector_kernel<<<1, n>>>(d_vec, d_output, n);
    cudaDeviceSynchronize();
    
    int h_output[n];
    cudaMemcpy(h_output, d_output, n * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Values:\n");
    for (int i = 0; i < n; i++) {
        int expected = i * 10;
        printf("  [%d] = %d (expected %d) %s\n", i, h_output[i], expected, 
               h_output[i] == expected ? "✓" : "✗");
        if (h_output[i] != expected) success = false;
    }
    
    cudaFree(d_results);
    cudaFree(d_output);
    cudaFree(d_vec);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_concurrent_vector_multi_thread() {
    printf("\n=== Testing ConcurrentVector Multi Thread ===\n");
    
    ensure_cv_allocator();
    
    ConcurrentVector<int>* d_vec;
    cudaMalloc(&d_vec, sizeof(ConcurrentVector<int>));
    
    init_vector_kernel<<<1, 1>>>(d_vec);
    cudaDeviceSynchronize();
    
    const int n_threads = 256;
    const int n_per_thread = 4;
    const int total = n_threads * n_per_thread;
    
    multi_thread_insert_kernel<<<4, 64>>>(d_vec, n_per_thread);
    cudaDeviceSynchronize();
    
    // Read back and verify size
    ConcurrentVector<int> h_vec;
    cudaMemcpy(&h_vec, d_vec, sizeof(ConcurrentVector<int>), cudaMemcpyDeviceToHost);
    
    printf("Expected size: %d, Actual size: %llu\n", total, h_vec.size_);
    bool success = (h_vec.size_ == total);
    
    cudaFree(d_vec);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

template<typename VecType>
static __global__ void verify_all_items_kernel(VecType* vec, uint64_t* bitarray, uint64_t* duplicate_count, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int value = (*vec)[tid];
        // Each value should be in range [0, n)
        if (value >= 0 && value < n) {
            // Set bit for this value and check if it was already set
            uint64_t mask = 1ULL << (value % 64);
            uint64_t old = atomicOr((unsigned long long int *)&bitarray[value / 64], mask);
            
            // If the bit was already set, we have a duplicate
            if (old & mask) {

                printf("Duplicate on value %d read in position %d\n", value, tid);
                atomicAdd((unsigned long long int *)duplicate_count, 1ULL);
            }
        } else {
            printf("value too large: %d\n", value);
        }
    }
}

int test_concurrent_vector_growth() {
    printf("\n=== Testing ConcurrentVector Growth ===\n");
    
    ensure_cv_allocator();
    
    ConcurrentVector<int, 4, 256>* d_vec;
    cudaMalloc(&d_vec, sizeof(ConcurrentVector<int, 4, 256>));
    
    init_vector_kernel<<<1, 1>>>(d_vec);
    cudaDeviceSynchronize();
    
    // Insert more than min_items to trigger growth
    const int n = 100;
    multi_thread_insert_kernel<<<2, 50>>>(d_vec, 1);
    cudaDeviceSynchronize();
    
    ConcurrentVector<int, 4, 256> h_vec;
    cudaMemcpy(&h_vec, d_vec, sizeof(ConcurrentVector<int, 4, 256>), cudaMemcpyDeviceToHost);
    
    printf("Inserted %d items, vector size: %llu\n", n, h_vec.size_);
    
    // Verify all items using bitarray
    const int bitarray_size = (n + 63) / 64;
    uint64_t* d_bitarray;
    uint64_t* d_duplicate_count;
    cudaMalloc(&d_bitarray, bitarray_size * sizeof(uint64_t));
    cudaMalloc(&d_duplicate_count, sizeof(uint64_t));
    cudaMemset(d_bitarray, 0, bitarray_size * sizeof(uint64_t));
    cudaMemset(d_duplicate_count, 0, sizeof(uint64_t));
    
    verify_all_items_kernel<<<(n + 255) / 256, 256>>>(d_vec, d_bitarray, d_duplicate_count, n);
    cudaDeviceSynchronize();
    
    uint64_t h_bitarray[bitarray_size];
    uint64_t h_duplicate_count;
    cudaMemcpy(h_bitarray, d_bitarray, bitarray_size * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_duplicate_count, d_duplicate_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    // Check that all values 0 to n-1 are present exactly once
    printf("Verifying all %d items are unique and in range:\n", n);
    bool success = (h_vec.size_ == n);
    
    if (h_duplicate_count > 0) {
        printf("  ERROR: Found %llu duplicate values\n", h_duplicate_count);
        success = false;
    }
    
    int missing = 0;
    for (int i = 0; i < n; i++) {
        int word = i / 64;
        int bit = i % 64;
        if (!(h_bitarray[word] & (1ULL << bit))) {
            if (missing < 10) {
                printf("  Value %d is missing\n", i);
            }
            missing++;
            success = false;
        }
    }
    
    if (missing > 0) {
        printf("  Total missing values: %d\n", missing);
    } else {
        printf("  All items present and unique ✓\n");
    }
    
    cudaFree(d_bitarray);
    cudaFree(d_duplicate_count);
    cudaFree(d_vec);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_concurrent_vector_large_scale() {
    printf("\n=== Testing ConcurrentVector Large Scale (1M items) ===\n");

    ensure_cv_allocator();

    // Use larger capacity for this test
    ConcurrentVector<int, 1, 2097152>* d_vec;
    cudaMalloc(&d_vec, sizeof(ConcurrentVector<int, 1, 2097152>));

    init_vector_kernel<<<1, 1>>>(d_vec);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Init error: %s\n", cudaGetErrorString(err));
        return TEST_FAILURE;
    }

    // Insert 1 million items with many threads.  Under compute-sanitizer the
    // per-atomic instrumentation overhead × 1M concurrent push_back's pushes
    // wall-clock past any reasonable SLURM budget.  Honor ANDES_SANITIZER=1
    // (set by run_tests.sh ahead of compute-sanitizer) by dropping the
    // workload an order of magnitude — still exercises the same growth +
    // concurrent-insert paths.
    const bool sanitizer_mode = (std::getenv("ANDES_SANITIZER") != nullptr);
    const int n_threads = 256;
    const int n_blocks  = sanitizer_mode ? 64 : 4096;
    const int total = n_threads * n_blocks;

    printf("Inserting %d items with %d blocks x %d threads%s...\n",
           total, n_blocks, n_threads,
           sanitizer_mode ? " (sanitizer-scaled)" : "");
    
    multi_thread_insert_kernel<<<n_blocks, n_threads>>>(d_vec, 1);
    cudaDeviceSynchronize();
    
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Insert error: %s\n", cudaGetErrorString(err));
        return TEST_FAILURE;
    }
    
    ConcurrentVector<int, 1, 2097152> h_vec;
    cudaMemcpy(&h_vec, d_vec, sizeof(ConcurrentVector<int, 1, 2097152>), cudaMemcpyDeviceToHost);
    
    printf("Expected size: %d, Actual size: %llu\n", total, h_vec.size_);
    bool success = (h_vec.size_ == total);
    
    if (h_vec.size_ == 0) {
        printf("ERROR: No items were inserted!\n");
        cudaFree(d_vec);
        return TEST_FAILURE;
    }
    
    // Verify all items using bitarray
    const int bitarray_size = (total + 63) / 64;
    uint64_t* d_bitarray;
    uint64_t* d_duplicate_count;
    cudaMalloc(&d_bitarray, bitarray_size * sizeof(uint64_t));
    cudaMalloc(&d_duplicate_count, sizeof(uint64_t));
    cudaMemset(d_bitarray, 0, bitarray_size * sizeof(uint64_t));
    cudaMemset(d_duplicate_count, 0, sizeof(uint64_t));
    
    printf("Verifying all %d items...\n", total);
    verify_all_items_kernel<<<(total + 255) / 256, 256>>>(d_vec, d_bitarray, d_duplicate_count, total);
    cudaDeviceSynchronize();
    
    uint64_t* h_bitarray = new uint64_t[bitarray_size];
    uint64_t h_duplicate_count;
    cudaMemcpy(h_bitarray, d_bitarray, bitarray_size * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_duplicate_count, d_duplicate_count, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    if (h_duplicate_count > 0) {
        printf("  ERROR: Found %llu duplicate values\n", h_duplicate_count);
        success = false;
    }
    
    // Check that all values are present
    int missing = 0;
    for (int i = 0; i < total; i++) {
        int word = i / 64;
        int bit = i % 64;
        if (!(h_bitarray[word] & (1ULL << bit))) {
            if (missing < 10) {
                printf("  Value %d is missing\n", i);
            }
            missing++;
            success = false;
        }
    }
    
    if (missing > 0) {
        printf("  Total missing values: %d\n", missing);
    } else {
        printf("  All items present and unique ✓\n");
    }
    
    delete[] h_bitarray;
    cudaFree(d_bitarray);
    cudaFree(d_duplicate_count);
    cudaFree(d_vec);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
