#include "memory_safety_wrapper.h"
#include <andes/utils/global_allocator.cuh>
#ifdef ANDES_TRACK_ALLOCS
#include <andes/utils/alloc_tracker.cuh>
#endif
#include "gallatin_allocator_inst.h"

#include <cstdio>
#include <cuda_runtime.h>

// 8 GiB pool — matches the project-wide floor (the allocator's perf rewrite
// trades higher memory use for speed, so every test now boots at least 8 GiB).
// Note: with ANDES_TRACK_ALLOCS on, the tracker's managed-memory table scales
// with pool size (default min_alloc=32, load=2 -> ~8 GiB managed).
static constexpr uint64_t POOL_BYTES = 8ULL * 1024 * 1024 * 1024;

extern "C" int memsafe_poison_enabled() {
#ifdef ANDES_POISON
    return 1;
#else
    return 0;
#endif
}

extern "C" int memsafe_track_enabled() {
#ifdef ANDES_TRACK_ALLOCS
    return 1;
#else
    return 0;
#endif
}

extern "C" int memsafe_init() {
    andes_test_init_global_allocator(POOL_BYTES, 42);
    #ifndef NDEBUG
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
    #endif
    cudaDeviceSynchronize();
    return TEST_SUCCESS;
}

extern "C" int memsafe_close() {
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return TEST_SUCCESS;
}

// =========================================================================
// Test 1: poison happy path
// =========================================================================

__global__ void poison_happy_path_kernel(int* result) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    constexpr int N = 4;
    constexpr uint64_t sizes[N] = {16, 64, 256, 1024};

    for (int i = 0; i < N; ++i) {
        void* p = andes::global_malloc(sizes[i]);
        if (p == nullptr) { *result = TEST_FAILURE; return; }

        // Write to every byte to make sure the user region is fully usable.
        char* cp = (char*)p;
        for (uint64_t j = 0; j < sizes[i]; ++j) cp[j] = (char)(j & 0xFF);

#ifdef ANDES_POISON
        // Round-trip through the explicit poison check (returns true here;
        // it would have already trapped on a violation).
        if (!andes::global_check_poison(p)) { *result = TEST_FAILURE; return; }
#endif
        andes::global_free(p);
    }
    *result = TEST_SUCCESS;
}

extern "C" int memsafe_test_poison_happy_path() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    int init = TEST_FAILURE;
    cudaMemcpy(d_result, &init, sizeof(int), cudaMemcpyHostToDevice);

    poison_happy_path_kernel<<<1, 1>>>(d_result);
    cudaError_t err = cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    if (err != cudaSuccess) return TEST_FAILURE;
    return result;
}

// =========================================================================
// Test 2: use-after-free pattern
// =========================================================================

#ifdef ANDES_POISON
__global__ void uaf_pattern_kernel(unsigned char* mirror, uint64_t n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    void* p = andes::global_malloc(n);
    if (p == nullptr) { for (uint64_t i = 0; i < n; ++i) mirror[i] = 0; return; }

    unsigned char* cp = (unsigned char*)p;
    for (uint64_t i = 0; i < n; ++i) cp[i] = 0xAA;

    // Capture the user-visible address so we can read it back after free.
    // After free the underlying chunk may be reused, but in this test we
    // make exactly one allocation so Gallatin returns it to its free list
    // without immediate re-handout.
    void* p_after = p;
    andes::global_free(p);

    unsigned char* cp_after = (unsigned char*)p_after;
    for (uint64_t i = 0; i < n; ++i) mirror[i] = cp_after[i];
}
#endif

extern "C" int memsafe_test_use_after_free_pattern() {
#ifndef ANDES_POISON
    return TEST_SUCCESS;  // Pattern fill only happens under poison; nothing to verify.
#else
    constexpr uint64_t N = 64;
    unsigned char* mirror;
    cudaMallocManaged(&mirror, N);
    for (uint64_t i = 0; i < N; ++i) mirror[i] = 0;

    uaf_pattern_kernel<<<1, 1>>>(mirror, N);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(mirror);
        return TEST_FAILURE;
    }

    int result = TEST_SUCCESS;
    for (uint64_t i = 0; i < N; ++i) {
        if (mirror[i] != 0xDF) {
            fprintf(stderr,
                    "[memsafe] use-after-free pattern mismatch at byte %llu: "
                    "got 0x%02x, expected 0xDF\n",
                    (unsigned long long)i, mirror[i]);
            result = TEST_FAILURE;
            break;
        }
    }
    cudaFree(mirror);
    return result;
#endif
}

// =========================================================================
// Test 3: leak tracker counts unreleased allocations
// =========================================================================

__global__ void leak_kernel(void** ptrs, uint64_t n, uint64_t keep_first) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (uint64_t i = 0; i < n; ++i) {
        ptrs[i] = andes::global_malloc(64);
    }
    for (uint64_t i = 0; i < keep_first; ++i) {
        andes::global_free(ptrs[i]);
        ptrs[i] = nullptr;
    }
    // The rest are intentionally leaked.
}

__global__ void leak_cleanup_kernel(void** ptrs, uint64_t n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (uint64_t i = 0; i < n; ++i) {
        if (ptrs[i] != nullptr) {
            andes::global_free(ptrs[i]);
            ptrs[i] = nullptr;
        }
    }
}

// =========================================================================
// Test 4: snapshot / diff
// =========================================================================

#ifdef ANDES_TRACK_ALLOCS
__global__ void snap_alloc_kernel(void** ptrs, uint64_t n, uint64_t keep) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (uint64_t i = 0; i < n; ++i) ptrs[i] = andes::global_malloc(48);
    for (uint64_t i = 0; i < keep; ++i) {
        andes::global_free(ptrs[i]);
        ptrs[i] = nullptr;
    }
}

__global__ void snap_cleanup_kernel(void** ptrs, uint64_t n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (uint64_t i = 0; i < n; ++i) {
        if (ptrs[i] != nullptr) {
            andes::global_free(ptrs[i]);
            ptrs[i] = nullptr;
        }
    }
}
#endif

extern "C" int memsafe_test_snapshot_diff(uint64_t n, uint64_t keep, uint64_t* out_diff_count) {
    *out_diff_count = 0;
#ifndef ANDES_TRACK_ALLOCS
    return TEST_SUCCESS;
#else
    // First, allocate some "background" allocations BEFORE the snapshot, so
    // there are unrelated live entries in the tracker.
    constexpr uint64_t BG = 4;
    void** d_bg;
    cudaMalloc(&d_bg, BG * sizeof(void*));
    snap_alloc_kernel<<<1, 1>>>(d_bg, BG, /*keep=*/0);
    cudaDeviceSynchronize();

    // Take snapshot here.
    auto snap = andes::take_snapshot();

    // Allocate N more, free `keep` of them. Diff should see (N - keep) new.
    void** d_ptrs;
    cudaMalloc(&d_ptrs, n * sizeof(void*));
    snap_alloc_kernel<<<1, 1>>>(d_ptrs, n, keep);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_bg); cudaFree(d_ptrs);
        return TEST_FAILURE;
    }

    *out_diff_count = andes::diff_against(snap, /*max_print=*/4);

    // Clean up: free both bg and the kept ones so the next test sees a
    // clean tracker.
    snap_cleanup_kernel<<<1, 1>>>(d_ptrs, n);
    snap_cleanup_kernel<<<1, 1>>>(d_bg, BG);
    err = cudaDeviceSynchronize();
    cudaFree(d_ptrs);
    cudaFree(d_bg);
    if (err != cudaSuccess) return TEST_FAILURE;
    return TEST_SUCCESS;
#endif
}

extern "C" int memsafe_test_leak_count(uint64_t n, uint64_t keep_first, uint64_t* out_leaks) {
    *out_leaks = 0;
#ifndef ANDES_TRACK_ALLOCS
    return TEST_SUCCESS;  // No tracker — caller treats this as "skipped".
#else
    void** d_ptrs;
    cudaMalloc(&d_ptrs, n * sizeof(void*));

    leak_kernel<<<1, 1>>>(d_ptrs, n, keep_first);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { cudaFree(d_ptrs); return TEST_FAILURE; }

    // Snapshot the leak count without destroying the tracker.
    *out_leaks = andes::report_leaks(/*max_print=*/4);

    // Now release the leaked allocations so the global teardown sees a clean
    // tracker (otherwise close() would re-report them and fail under -Werror
    // pedantic test runners).
    leak_cleanup_kernel<<<1, 1>>>(d_ptrs, n);
    err = cudaDeviceSynchronize();
    cudaFree(d_ptrs);
    if (err != cudaSuccess) return TEST_FAILURE;

    return TEST_SUCCESS;
#endif
}
