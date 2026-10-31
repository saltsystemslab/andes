// andes::runtime: one object that builds the executor and the device allocator
// from one memory budget.

#include "runtime_wrapper.h"
#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

using namespace andes;

namespace {

struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint64_t n) const { return DIMS<1>(n); }
};
struct TaskIdPlusOne {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const { return wrap((uint64_t)ctx.get_task_id() + 1); }
};

// sum_{i=1..n} i, computed on `rt` via flow(rt).
template <typename R>
uint64_t triangle_on(R& rt, uint64_t n) {
    auto f = flow(rt).for_each(SpawnN{}).transform(TaskIdPlusOne{}).reduce(sum_reducer<uint64_t>()).finalize_with_result();
    auto h = f.submit(n);
    rt.launch_tasks();
    cudaDeviceSynchronize();
    return h.get();
}
// Same, through a raw executor pointer (the pre-runtime spelling).
template <typename E>
uint64_t triangle_on_exec(E* exec, uint64_t n) {
    auto f = flow(exec).for_each(SpawnN{}).transform(TaskIdPlusOne{}).reduce(sum_reducer<uint64_t>()).finalize_with_result();
    auto h = f.submit(n);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    return h.get();
}
constexpr uint64_t tri(uint64_t n) { return n * (n + 1) / 2; }

}  // namespace

extern "C" void test_runtime_default_flow(int* result) {
    *result = 0;
    andes::runtime rt;
    const uint64_t n = 1u << 20;
    uint64_t a = triangle_on(rt, n);
    uint64_t b = triangle_on_exec(rt.executor(), n);
    if (a != tri(n) || b != tri(n)) { printf("default flow: %llu %llu expected %llu\n", (unsigned long long)a, (unsigned long long)b, (unsigned long long)tri(n)); return; }
    if (rt.executor_bytes() == 0 || rt.allocator_bytes() < ANDES_MIN_POOL_BYTES) { printf("default sizes: exec %llu alloc %llu\n", (unsigned long long)rt.executor_bytes(), (unsigned long long)rt.allocator_bytes()); return; }
    *result = 1;
}

extern "C" void test_runtime_explicit_budget(int* result) {
    *result = 0;
    const uint64_t budget = 12ULL << 30;
    andes::runtime rt(runtime_config{}.memory(budget).max_threads_per_task(1u << 20));
    if (rt.executor_bytes() == 0 || rt.executor_bytes() + rt.allocator_bytes() != budget) {
        printf("budget: exec %llu + alloc %llu != %llu\n", (unsigned long long)rt.executor_bytes(), (unsigned long long)rt.allocator_bytes(), (unsigned long long)budget);
        return;
    }
    if (triangle_on(rt, 100000) != tri(100000)) return;
    *result = 1;
}

extern "C" void test_runtime_budget_too_small(int* result) {
    *result = 0;
    bool threw = false;
    try {
        andes::runtime rt(runtime_config{}.memory(1ULL << 30));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) { printf("too-small budget did not throw\n"); return; }
    if (global_gallatin_singleton::read_instance() != nullptr) { printf("allocator left initialized after failed runtime\n"); return; }
    // The process must still be usable afterwards.
    andes::runtime rt;
    if (triangle_on(rt, 1000) != tri(1000)) return;
    *result = 1;
}

extern "C" void test_runtime_custom_and_extra_executor(int* result) {
    *result = 0;
    using Exec256 = Executor<GpuTaskBase*, 256>;
    andes::basic_runtime<Exec256> rt(runtime_config{}.max_threads_per_task(1u << 30).smem_bytes(4096));
    if (triangle_on(rt, 1u << 18) != tri(1u << 18)) { printf("custom runtime flow failed\n"); return; }
    Exec256* extra = rt.make_executor(runtime_config{}.max_threads_per_task(1u << 16).pool_capacity(1u << 20));
    if (extra == nullptr || extra == rt.executor()) return;
    if (triangle_on_exec(extra, 50000) != tri(50000)) { printf("extra executor flow failed\n"); return; }
    *result = 1;
}

extern "C" void test_runtime_sequential(int* result) {
    *result = 0;
    for (int i = 0; i < 2; ++i) {
        andes::runtime rt(runtime_config{}.memory(12ULL << 30));
        if (triangle_on(rt, 4096) != tri(4096)) { printf("sequential runtime %d failed\n", i); return; }
    }
    if (global_gallatin_singleton::read_instance() != nullptr) { printf("allocator left initialized after runtime scope\n"); return; }
    *result = 1;
}
