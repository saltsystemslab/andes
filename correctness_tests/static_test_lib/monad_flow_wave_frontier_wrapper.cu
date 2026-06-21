// Wave + frontier monadic-dispatch tests, isolated in their own TU so the
// cudafe1 stub generator for monad_flow_wrapper.cu doesn't accumulate the
// heavy wave/frontier kernel template instantiations on top of everything
// else there.

#include "monad_flow_wrapper.h"

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/wave.cuh>
#include <andes/core/frontier.cuh>
#include <andes/utils/monad_traits.cuh>
#include "gallatin_allocator_inst.h"

#include <stdio.h>
#include <cuda_runtime.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static bool wf_allocator_initialized = false;
static void ensure_allocator_monad_wf() {
    if (!wf_allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        wf_allocator_initialized = true;
    }
}

// ── Monadic wave ──────────────────────────────────────────────────────

struct MonadWaveTick {
    unsigned long long* counter;
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t x) const {
        atomicAdd(counter, (unsigned long long)x);
        return wrap(x);
    }
};

struct MonadWaveTerminate {
    __device__ uint32_t operator()(uint64_t&) const { return 0; }
};

struct MonadWaveStore {
    uint64_t* out;
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t x) const {
        *out = x;
        return wrap(x);
    }
};

static int run_monad_wave_pipeline(Maybe<uint64_t> input,
                                    uint64_t& out_counter,
                                    uint64_t& out_stored,
                                    bool& out_was_skipped) {
    ensure_allocator_monad_wf();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    unsigned long long* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(unsigned long long));
    *d_counter = 0;

    uint64_t* d_stored = nullptr;
    cudaMallocManaged(&d_stored, sizeof(uint64_t));
    *d_stored = 9999;
    cudaDeviceSynchronize();

    auto main_flow = flow(executor)
        .wave(MonadWaveTick{d_counter}, wave_sync(MonadWaveTerminate{}))
        .transform(MonadWaveStore{d_stored});

    auto finalized = main_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error (wave): %s\n", cudaGetErrorString(err));
        cudaFree(d_counter); cudaFree(d_stored);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_counter = (uint64_t)(*d_counter);
    out_stored = *d_stored;
    out_was_skipped = (out_stored == 9999);
    cudaFree(d_counter); cudaFree(d_stored);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

int test_monad_wave_present_and_empty() {
    {
        uint64_t counter = 0, stored = 0; bool skipped = true;
        if (run_monad_wave_pipeline(Maybe<uint64_t>{7}, counter, stored, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (skipped || counter != 7 || stored != 7) {
            printf("[wave/present] expected counter=7 stored=7 not-skipped, got counter=%llu stored=%llu skipped=%d\n",
                   (unsigned long long)counter, (unsigned long long)stored, (int)skipped);
            return TEST_FAILURE;
        }
    }
    {
        uint64_t counter = 99, stored = 99; bool skipped = false;
        if (run_monad_wave_pipeline(Maybe<uint64_t>{}, counter, stored, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (counter != 0 || stored != 0) {
            printf("[wave/empty] expected counter=0 stored=0, got counter=%llu stored=%llu\n",
                   (unsigned long long)counter, (unsigned long long)stored);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

// ── Monadic frontier ──────────────────────────────────────────────────

struct MonadFrontierFanOut {
    unsigned long long* counter;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t value) const {
        atomicAdd(counter, 1ULL);
        if (value > 0) {
            for (uint32_t i = 0; i < value; ++i) ctx.spawn((uint32_t)0);
        }
        ctx.kill_task();
        return wrap();
    }
};

struct MonadFrontierCap {
    uint32_t cap;
    __device__ uint32_t operator()(uint32_t) const { return cap; }
};

static int run_monad_frontier_pipeline(Maybe<uint32_t> input, uint64_t& out_counter) {
    ensure_allocator_monad_wf();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    unsigned long long* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(unsigned long long));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto main_flow = flow(executor)
        .frontier(MonadFrontierFanOut{d_counter}, MonadFrontierCap{1024});

    auto finalized = main_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error (frontier): %s\n", cudaGetErrorString(err));
        cudaFree(d_counter);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_counter = (uint64_t)(*d_counter);
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

int test_monad_frontier_present_and_empty() {
    {
        uint64_t counter = 0;
        if (run_monad_frontier_pipeline(Maybe<uint32_t>{5}, counter) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (counter != 6) {
            printf("[frontier/present] expected counter=6, got %llu\n",
                   (unsigned long long)counter);
            return TEST_FAILURE;
        }
    }
    {
        uint64_t counter = 99;
        if (run_monad_frontier_pipeline(Maybe<uint32_t>{}, counter) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (counter != 0) {
            printf("[frontier/empty] expected counter=0, got %llu\n",
                   (unsigned long long)counter);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}
