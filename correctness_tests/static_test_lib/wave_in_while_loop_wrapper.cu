#include "wave_in_while_loop_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/wave.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static bool allocator_initialized = false;

void ensure_allocator_wave_in_while_loop() {
    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("ERROR during allocator init: %s\n", cudaGetErrorString(err));
        }
        allocator_initialized = true;
    }
}

// Wave functor — does nothing (per-iteration work is unimportant; the bug
// is about the wave's terminal handoff). Kills the task so no spurious
// continuation is created when the wave is non-terminal.
struct WaveNoop {
    template<typename Ctx, typename A>
    __device__ CudaTuple<> operator()(Ctx& ctx, A) const {
        ctx.kill_task();
        return wrap();
    }
};

// Sync selector that always returns 0 — wave terminates after one pass.
struct SelTerminate {
    __device__ uint32_t operator()(int& /*x*/) const { return 0; }
};

// Sync selector that returns 1 until a captured device counter hits 0.
// Uses a saturating CAS-decrement so that surplus selector calls do not
// underflow the unsigned counter back to UINT32_MAX and re-arm the wave —
// once `remaining` reaches 0 we want every further call to terminate.
struct SelCountdown {
    uint32_t* remaining;
    __device__ uint32_t operator()(int& /*x*/) const {
        uint32_t prev = *remaining;
        while (prev > 0) {
            uint32_t old = atomicCAS(remaining, prev, prev - 1);
            if (old == prev) break;
            prev = old;
        }
        return (prev > 1) ? 1u : 0u;
    }
};

// Light (non-sync) selector — same termination behavior, different
// dispatch path inside wave_kernel.
struct SelTerminateLight {
    __device__ uint32_t operator()(int& /*x*/) const { return 0; }
};

struct LessThanLimit {
    int limit;
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int x) const { return x < limit; }
};

struct Bump {
    template<typename Ctx, typename A>
    __device__ CudaTuple<int> operator()(Ctx&, A x) const { return wrap(int(x) + 1); }
};

struct StoreInt {
    int* result_ptr;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

static TestExecutor* make_executor() {
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 64;
    return TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
}

int test_transform_then_wave_body() {
    ensure_allocator_wave_in_while_loop();

    TestExecutor* executor = make_executor();
    if (executor == nullptr) return 0;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, -1, sizeof(int));

    auto body = flow(executor)
        .transform(Bump{})
        .wave(WaveNoop{}, wave_sync(SelTerminate{}));

    auto main_flow = flow(executor)
        .while_loop(LessThanLimit{3}, body)
        .transform(StoreInt{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(0);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    printf("transform_then_wave_body: expected 3, got %d\n", h_result);
    return (h_result == 3) ? 1 : 0;
}

int test_wave_multiple_relaunches_body() {
    ensure_allocator_wave_in_while_loop();

    TestExecutor* executor = make_executor();
    if (executor == nullptr) return 0;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, -1, sizeof(int));

    // Countdown counter shared across all wave terminations. The loop runs
    // for 3 iterations and we want 3 relaunches per iteration before each
    // termination — 3 * 3 = 9 selector "continue" returns before the final
    // "0" on iteration 3.
    uint32_t* d_remaining;
    cudaMalloc(&d_remaining, sizeof(uint32_t));
    uint32_t initial = 9;
    cudaMemcpy(d_remaining, &initial, sizeof(uint32_t), cudaMemcpyHostToDevice);

    auto body = flow(executor)
        .transform(Bump{})
        .wave(WaveNoop{}, wave_sync(SelCountdown{d_remaining}));

    auto main_flow = flow(executor)
        .while_loop(LessThanLimit{3}, body)
        .transform(StoreInt{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(0);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    cudaFree(d_remaining);
    TestExecutor::free_on_device(executor);

    printf("wave_multiple_relaunches_body: expected 3, got %d\n", h_result);
    return (h_result == 3) ? 1 : 0;
}

// Static-wrapped wave: exercises the wave_static_kernel template
// instantiation chain and its recursive self-launch at wave.cuh:293.
// Without this test, the explicit-template-args bug at the self-launch
// site (bug #9) compiles cleanly because no flow elsewhere in the suite
// hits the static path.
int test_static_selector_wave_body() {
    ensure_allocator_wave_in_while_loop();

    TestExecutor* executor = make_executor();
    if (executor == nullptr) return 0;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, -1, sizeof(int));

    auto body = flow(executor)
        .transform(Bump{})
        .wave(WaveNoop{}, wave_static(SelTerminate{}));

    auto main_flow = flow(executor)
        .while_loop(LessThanLimit{3}, body)
        .transform(StoreInt{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(0);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    printf("static_selector_wave_body: expected 3, got %d\n", h_result);
    return (h_result == 3) ? 1 : 0;
}

int test_light_selector_wave_body() {
    ensure_allocator_wave_in_while_loop();

    TestExecutor* executor = make_executor();
    if (executor == nullptr) return 0;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, -1, sizeof(int));

    auto body = flow(executor)
        .transform(Bump{})
        .wave(WaveNoop{}, SelTerminateLight{});

    auto main_flow = flow(executor)
        .while_loop(LessThanLimit{3}, body)
        .transform(StoreInt{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(0);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    printf("light_selector_wave_body: expected 3, got %d\n", h_result);
    return (h_result == 3) ? 1 : 0;
}
