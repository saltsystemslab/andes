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

// Functors for the empty-for_each device-trap case.
struct EmptyForEach { template<class C> __device__ DIMS<1> operator()(C&, int) const { return DIMS<1>(0); } };  // 0 tasks, NOT .may_be_empty()
struct TidI         { template<class C> __device__ CudaTuple<int> operator()(C& c, int) const { return wrap((int)c.get_task_id()); } };
struct SumI {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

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
    } else if (std::strcmp(name, "empty-for-each") == 0) {
        // DEVICE trap (not a host abort): a for_each expanding to 0 tasks without
        // .may_be_empty() hits the ANDES_CHECK in task.cuh's FOR_EACH handler.
        // Run the flow and fall through to the cudaDeviceSynchronize below, which
        // observes the device trap.
        auto* e = TrapExecutor::generate_on_device(32, 1'000'000, 4'000, 1024);
        auto h = flow(e)
                     .for_each(EmptyForEach{})     // DIMS<1>(0), unmarked
                     .transform(TidI{})
                     .reduce(ReducerWrapper<SumI>{})
                     .finalize_with_result()
                     .submit(0);
        (void)h;
        e->launch_tasks();
    } else if (std::strcmp(name, "tid-not-coordinate") == 0) {
        // DEVICE trap: get_task_id() read in a NON-coordinate stage (a transform
        // on the seed task, with no upstream for_each/subtask) hits the
        // ANDES_DEBUG guard in TaskPathContext::get_task_id(). This is the class
        // of silent bug where a for_each coordinate read two+ hops downstream
        // returns a meaningless 0.
        auto* e = TrapExecutor::generate_on_device(32, 1'000'000, 4'000, 1024);
        auto h = flow(e)
                     .transform(TidI{})   // reads get_task_id() with no coordinate
                     .finalize_with_result()
                     .submit(0);
        (void)h;
        e->launch_tasks();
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
