// SPDX-License-Identifier: BSD-3-Clause
//
// Trigger sites for the ANDES_DEBUG safety checks, one per subprocess. See
// andes_debug_trap_wrapper.h. Real work happens only under -DANDES_DEBUG; the
// driver GTEST_SKIPs otherwise.
#include "andes_debug_trap_wrapper.h"
#include "gallatin_allocator_inst.h"
#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

using namespace andes;
using TrapExecutor = Executor<GpuTaskBase*, 256>;

static void ensure_alloc() {
    static bool init = false;
    if (!init) { andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42); init = true; }
}

int andes_debug_run_trap(const char* name) {
    ensure_alloc();

    // Host-side config-validation checks (ANDES_HOST_CHECK -> "[andes] check
    // failed" + std::abort before returning). Each passes a value the executor
    // must reject: a 0 here otherwise causes a device divide-by-zero or a
    // degenerate executor far from the cause.
    if (std::strcmp(name, "config-slots-zero") == 0) {
        auto* e = TrapExecutor::generate_on_device(32, 1'000'000, 100'000ULL, /*slots_per_block=*/0, 128);
        (void)e;
    } else if (std::strcmp(name, "config-nqueues-zero") == 0) {
        auto* e = TrapExecutor::generate_on_device(/*n_queues=*/0, 1'000'000, 100'000ULL, 1024, 128);
        (void)e;
    } else if (std::strcmp(name, "config-pool-zero") == 0) {
        auto* e = TrapExecutor::generate_on_device(32, 1'000'000, /*blocks_in_pool=*/0, 1024, 128);
        (void)e;
    } else if (std::strcmp(name, "max-threads-nonpow2") == 0) {
        auto* e = TrapExecutor::builder().max_threads_per_task(1000).build();  // 1000 is not a power of two
        (void)e;
    } else if (std::strcmp(name, "tasks-per-queue-overflow") == 0) {
        // Explicit pool too small to back the requested tasks_per_queue depth:
        // 1 block * 64 slots = 64 < 1'000'000 -> invariant check aborts in build().
        auto* e = TrapExecutor::builder()
                      .max_threads_per_task(512)
                      .tasks_per_queue(1'000'000)
                      .pool_blocks(1)
                      .slots_per_block(64)
                      .build();
        (void)e;
    } else {
        std::fprintf(stderr, "ANDES_TRAP_BADNAME name=%s\n", name);
        return 2;
    }

    // Reached only if the check did NOT fire. A latent device trap would surface
    // on the next sync; otherwise report the miss.
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ANDES_TRAP_FIRED name=%s cuda_err=%s\n", name, cudaGetErrorString(err));
        return 42;
    }
    std::fprintf(stderr, "ANDES_TRAP_MISSED name=%s (check did not fire)\n", name);
    return 0;
}

int andes_debug_trap_enabled() {
#ifdef ANDES_DEBUG
    return 1;
#else
    return 0;
#endif
}

static __global__ void andes_debug_noop_kernel() {}
int andes_debug_sanitizer_touch() {
    andes_debug_noop_kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    return 0;
}
