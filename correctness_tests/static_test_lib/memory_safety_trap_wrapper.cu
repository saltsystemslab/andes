// SPDX-License-Identifier: BSD-3-Clause
#include "memory_safety_trap_wrapper.h"
#include "gallatin_allocator_inst.h"
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/alloc_tracker.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

namespace ms = andes;

// Out-of-bounds write: allocate 40 bytes, write 48 — the 8 bytes past the user
// region clobber the trailing red zone, so global_free's poison check traps.
// Requires ANDES_POISON.
static __global__ void trap_oob_kernel() {
    if (threadIdx.x != 0) return;
    void* p = ms::global_malloc(40);
    char* cp = static_cast<char*>(p);
    for (int i = 0; i < 48; ++i) cp[i] = static_cast<char>(0xAA);
    ms::global_free(p);  // poison check fires here
}

// Double-free: the second free trips the allocation tracker's slot CAS.
// Requires ANDES_TRACK_ALLOCS (also caught by poison if enabled).
static __global__ void trap_double_free_kernel() {
    if (threadIdx.x != 0) return;
    void* p = ms::global_malloc(32);
    ms::global_free(p);
    ms::global_free(p);  // second free traps
}

// Free of a wild, never-allocated pointer — the tracker scans, finds no match,
// and traps. Requires ANDES_TRACK_ALLOCS.
static __global__ void trap_unknown_free_kernel() {
    if (threadIdx.x != 0) return;
    void* p = ms::global_malloc(16);
    void* fake = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(p) + 0x1000);
    ms::global_free(fake);  // untracked pointer traps
}

int memsafe_run_trap(const char* name) {
    // 8 GiB pool — the current Gallatin needs a multi-GiB pool to boot/malloc
    // (matches the rest of the test suite).
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);

    if (std::strcmp(name, "oob") == 0)               trap_oob_kernel<<<1, 1>>>();
    else if (std::strcmp(name, "double-free") == 0)  trap_double_free_kernel<<<1, 1>>>();
    else if (std::strcmp(name, "unknown-free") == 0) trap_unknown_free_kernel<<<1, 1>>>();
    else { std::fprintf(stderr, "ANDES_TRAP_BADNAME name=%s\n", name); return 2; }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        // A device trap poisoned the context — exactly what a detected
        // corruption should do. Report it and exit non-zero.
        std::fprintf(stderr, "ANDES_TRAP_FIRED name=%s cuda_err=%s\n",
                     name, cudaGetErrorString(err));
        return 42;
    }
    // Kernel completed cleanly — the corruption was NOT detected.
    std::fprintf(stderr, "ANDES_TRAP_MISSED name=%s (corruption not detected)\n", name);
    return 0;
}

int memsafe_trap_poison_enabled() {
#ifdef ANDES_POISON
    return 1;
#else
    return 0;
#endif
}

int memsafe_trap_track_enabled() {
#ifdef ANDES_TRACK_ALLOCS
    return 1;
#else
    return 0;
#endif
}

// See header: guarantees the driver process makes one instrumented CUDA call so
// compute-sanitizer doesn't exit non-zero on the otherwise CUDA-less driver.
static __global__ void memsafe_noop_kernel() {}
int memsafe_sanitizer_touch() {
    memsafe_noop_kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    return 0;
}
