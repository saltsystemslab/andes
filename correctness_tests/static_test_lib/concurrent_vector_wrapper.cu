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
#include <vector>
#include <algorithm>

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

// ---------------------------------------------------------------------------
// Warp-aggregated appends, exact contents, reserve, published readers
// ---------------------------------------------------------------------------
using CVInt = ConcurrentVector<int>;

template<typename VecType>
static __global__ void init_vectors_kernel(VecType* vecs, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        for (int i = 0; i < n; i++) vecs[i].init();
}

static __global__ void mixed_push_kernel(CVInt* vecs, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) vecs[tid % 3].push_back(tid);
}

static __global__ void collect_kernel(CVInt* vec, int* out, uint64_t n) {
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = (*vec)[i];
}

template<typename VecType>
static __global__ void size_kernel(VecType* vec, unsigned long long* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = vec->size();
}

static bool read_back(CVInt* vec, uint64_t n, std::vector<int>& host) {
    int* d_out; cudaMalloc(&d_out, (n ? n : 1) * sizeof(int));
    collect_kernel<<<(unsigned)((n + 255) / 256), 256>>>(vec, d_out, n);
    host.resize(n);
    bool ok = cudaMemcpy(host.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d_out);
    return ok && cudaDeviceSynchronize() == cudaSuccess;
}

static unsigned long long size_of(CVInt* vec) {
    unsigned long long* d; cudaMalloc(&d, sizeof(unsigned long long));
    size_kernel<<<1, 1>>>(vec, d);
    unsigned long long h = 0;
    cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(d);
    return h;
}

int test_concurrent_vector_mixed_vectors_per_warp() {
    ensure_cv_allocator();
    const int n = 300000;
    CVInt* vecs; cudaMalloc(&vecs, 3 * sizeof(CVInt));
    init_vectors_kernel<<<1, 1>>>(vecs, 3);
    mixed_push_kernel<<<(n + 255) / 256, 256>>>(vecs, n);
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(vecs); return TEST_FAILURE; }
    int fail = 0;
    for (int v = 0; v < 3; v++) {
        uint64_t expect = (uint64_t)(n - v + 2) / 3;
        uint64_t got = size_of(vecs + v);
        std::vector<int> h;
        if (got != expect || !read_back(vecs + v, got, h)) { fail = 1; break; }
        std::sort(h.begin(), h.end());
        for (uint64_t i = 0; i < got; i++)
            if (h[i] != (int)(v + 3 * i)) { fail = 1; break; }
    }
    cudaFree(vecs);
    printf("MixedVectorsPerWarp: %s\n", fail ? "FAIL" : "PASS");
    return fail ? TEST_FAILURE : TEST_SUCCESS;
}

static __global__ void push_iota_kernel(CVInt* vec, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) vec->push_back(tid);
}

int test_concurrent_vector_exact_contents() {
    ensure_cv_allocator();
    const int n = 2'000'003;   // spans many levels at min_items = 64
    CVInt* vec; cudaMalloc(&vec, sizeof(CVInt));
    init_vectors_kernel<<<1, 1>>>(vec, 1);
    push_iota_kernel<<<(n + 255) / 256, 256>>>(vec, n);
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(vec); return TEST_FAILURE; }
    std::vector<int> h;
    int fail = (size_of(vec) != (unsigned long long)n) || !read_back(vec, n, h);
    if (!fail) {
        std::vector<char> seen(n, 0);
        for (int x : h) { if (x < 0 || x >= n || seen[x]) { fail = 1; break; } seen[x] = 1; }
    }
    cudaFree(vec);
    printf("ExactContents: %s\n", fail ? "FAIL" : "PASS");
    return fail ? TEST_FAILURE : TEST_SUCCESS;
}

static __global__ void reserve_kernel(CVInt* vec, uint64_t n, int* all_allocated) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        vec->init();
        vec->reserve(n);
        int ok = 1;
        for (uint64_t k = 0; k <= vec->get_directory_index(n - 1); k++)
            if (vec->directory[k] == nullptr) ok = 0;
        *all_allocated = ok;
    }
}

int test_concurrent_vector_reserve() {
    ensure_cv_allocator();
    const int n = 1'000'000;
    CVInt* vec; cudaMalloc(&vec, sizeof(CVInt));
    int* d_ok; cudaMalloc(&d_ok, sizeof(int));
    reserve_kernel<<<1, 1>>>(vec, n, d_ok);
    push_iota_kernel<<<(n + 255) / 256, 256>>>(vec, n);
    int ok = 0;
    if (cudaDeviceSynchronize() != cudaSuccess) ok = 0;
    else cudaMemcpy(&ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int> h;
    int fail = !ok || size_of(vec) != (unsigned long long)n || !read_back(vec, n, h);
    if (!fail) { std::sort(h.begin(), h.end()); for (int i = 0; i < n; i++) if (h[i] != i) { fail = 1; break; } }
    cudaFree(vec); cudaFree(d_ok);
    printf("Reserve: %s\n", fail ? "FAIL" : "PASS");
    return fail ? TEST_FAILURE : TEST_SUCCESS;
}

struct PubItem { uint32_t tid; uint32_t magic; };
static constexpr uint32_t PUB_MAGIC = 0xC0FFEEu;
using CVPub = ConcurrentVector<PubItem, 64, (1ull << 26), /*Published=*/true>;

static __global__ void pub_prepare_kernel(CVPub* vec, uint64_t n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { vec->init(); vec->reserve(n); }
}
static __global__ void pub_poison_kernel(CVPub* vec, uint64_t n) {
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (i < n) (*vec)[i] = PubItem{0u, 0u};
}
// Even blocks write; odd blocks read the published prefix while writes run.
static __global__ void pub_mixed_kernel(CVPub* vec, uint32_t n_writers, unsigned long long* bad,
                                        unsigned long long* reads) {
    const uint32_t wblock = blockIdx.x / 2;
    if ((blockIdx.x & 1u) == 0) {
        uint32_t tid = wblock * blockDim.x + threadIdx.x;
        if (tid < n_writers) vec->push_back_published(PubItem{tid, PUB_MAGIC});
    } else {
        uint64_t cursor = 0, my_bad = 0, my_reads = 0;
        for (int pass = 0; pass < 64; pass++) {
            const uint64_t from = cursor;
            cursor = vec->for_each_published(from, [&](uint64_t i, const PubItem& it) {
                if ((i - from) % blockDim.x == threadIdx.x) {
                    my_reads++;
                    if (it.magic != PUB_MAGIC || it.tid >= n_writers) my_bad++;
                }
            });
        }
        if (my_bad) atomicAdd(bad, my_bad);
        atomicAdd(reads, my_reads);
    }
}
static __global__ void pub_final_kernel(CVPub* vec, unsigned long long* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { out[0] = vec->published_size(); out[1] = vec->size(); }
}

int test_concurrent_vector_published_concurrent_readers() {
    ensure_cv_allocator();
    const uint32_t n = 1u << 20;
    const uint32_t bs = 256, writer_blocks = (n + bs - 1) / bs;
    CVPub* vec; cudaMalloc(&vec, sizeof(CVPub));
    unsigned long long* d; cudaMalloc(&d, 4 * sizeof(unsigned long long));
    cudaMemset(d, 0, 4 * sizeof(unsigned long long));
    pub_prepare_kernel<<<1, 1>>>(vec, n);
    pub_poison_kernel<<<writer_blocks, bs>>>(vec, n);
    pub_mixed_kernel<<<2 * writer_blocks, bs>>>(vec, n, d, d + 1);
    pub_final_kernel<<<1, 1>>>(vec, d + 2);
    unsigned long long h[4] = {0, 0, 0, 0};
    int fail = cudaDeviceSynchronize() != cudaSuccess;
    if (!fail) cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    fail = fail || h[0] != 0 || h[2] != n || h[3] != n;
    printf("PublishedConcurrentReaders: bad=%llu reads=%llu published=%llu size=%llu %s\n",
           h[0], h[1], h[2], h[3], fail ? "FAIL" : "PASS");
    cudaFree(vec); cudaFree(d);
    return fail ? TEST_FAILURE : TEST_SUCCESS;
}
