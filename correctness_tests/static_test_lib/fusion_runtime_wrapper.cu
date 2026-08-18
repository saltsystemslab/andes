// SPDX-License-Identifier: BSD-3-Clause
#include "fusion_runtime_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include "gallatin_allocator_inst.h"
#include <cstdint>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_allocator_fusion() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        initialized = true;
    }
}

// N elements; the filter keeps the first half (tid < N/2), then each survivor
// becomes (tid+1)*2. Sum over tid in [0, N/2) of (tid+1)*2 = N/2 * (N/2 + 1).
static constexpr uint64_t FN = 1000000;
static constexpr uint64_t FHALF = FN / 2;
static constexpr uint64_t FEXPECTED = FHALF * (FHALF + 1);  // 250,000,500,000

struct FGen {
    template<typename C> __device__ DIMS<1> operator()(C& ctx, uint64_t) const { return DIMS<1>(FN); }
};
struct FTid {  // value := 0-based child index
    template<typename C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint64_t) const {
        return wrap((uint64_t)ctx.get_task_id());
    }
};
struct FKeepFirstHalf {  // fusable filter: keep tid < N/2 (value == tid here)
    template<typename C> __device__ bool operator()(C& ctx, uint64_t v) const { return v < FHALF; }
};
struct FPlus1 {
    template<typename C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint64_t v) const { return wrap(v + 1); }
};
struct FTimes2 {
    template<typename C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint64_t v) const { return wrap(v * 2); }
};
// Non-fusable identity barrier: spawns exactly one child carrying the same
// value, so it splits the fused chain without changing the computation.
struct FSpawnOne {
    template<typename C> __device__ DIMS<1> operator()(C& ctx, uint64_t) const { return DIMS<1>(1); }
};
struct FSum {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd((unsigned long long*)acc, (unsigned long long)v);
    }
};

// Adjacent transform/filter/transform/transform fuse into a single kernel.
int test_fusion_fused_chain() {
    ensure_allocator_fusion();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto finalized = flow(executor)
        .for_each(FGen{})
        .transform(FTid{})
        .filter(FKeepFirstHalf{})
        .transform(FPlus1{})
        .transform(FTimes2{})
        .reduce(ReducerWrapper<FSum>{})
        .finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);
    if (value != FEXPECTED) {
        fprintf(stderr, "[fusion fused] got %llu, expected %llu\n",
                (unsigned long long)value, (unsigned long long)FEXPECTED);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// Same computation, but a non-fusable for_each barrier splits the chain into
// separate kernels. Result must be identical to the fused version.
int test_fusion_broken_equivalence() {
    ensure_allocator_fusion();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 10'000'000, 10'000, 1024);
    if (!executor) return TEST_FAILURE;

    auto finalized = flow(executor)
        .for_each(FGen{})
        .transform(FTid{})
        .filter(FKeepFirstHalf{})
        .for_each(FSpawnOne{})     // fusion barrier (identity: 1 child per survivor)
        .transform(FPlus1{})
        .transform(FTimes2{})
        .reduce(ReducerWrapper<FSum>{})
        .finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);
    if (value != FEXPECTED) {
        fprintf(stderr, "[fusion broken] got %llu, expected %llu\n",
                (unsigned long long)value, (unsigned long long)FEXPECTED);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}
