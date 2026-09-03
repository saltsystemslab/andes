// Tests for the device-resident pipeline operator (while_loop-of-subflows sugar).
// Functors at TU scope per the cudafe stub-generator convention.

#include "pipeline_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/pipeline.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/device_buffer.cuh>
#include "gallatin_allocator_inst.h"

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// value-carry stages (int -> int)
struct PAddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x + 1); }
};
struct PTimesTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x * 2); }
};
struct PGE100 {  // until: stop when x >= 100
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x) const { return x >= 100; }
};
struct PGE5 {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x) const { return x >= 5; }
};

// shared-state stages (int* -> int*, mutate in place)
struct PIncrPtr {
    template<typename Ctx>
    __device__ CudaTuple<int*> operator()(Ctx& ctx, int* s) const { *s += 1; return wrap(s); }
};
struct PDoublePtr {
    template<typename Ctx>
    __device__ CudaTuple<int*> operator()(Ctx& ctx, int* s) const { *s *= 2; return wrap(s); }
};
struct PPtrGE100 {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int* s) const { return *s >= 100; }
};

static TestExecutor* make_pipe_exec() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();
    return TestExecutor::generate_on_device(32, 4096, 128, 128);
}

extern "C" int test_pipeline_two_stage_value() {
    TestExecutor* e = make_pipe_exec();
    if (!e) { andes_test_free_global_allocator(); return 0; }

    auto stage1 = flow(e).transform(PAddOne{});
    auto stage2 = flow(e).transform(PTimesTwo{});
    int r = pipeline(e)
        .stage(stage1)
        .stage(stage2)
        .until(PGE100{})
        .run(0);   // 0->2->6->14->30->62->126 (stop)

    TestExecutor::free_on_device(e);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return (r == 126) ? 1 : 0;
}

extern "C" int test_pipeline_single_stage() {
    TestExecutor* e = make_pipe_exec();
    if (!e) { andes_test_free_global_allocator(); return 0; }

    auto stage1 = flow(e).transform(PAddOne{});
    int r = pipeline(e)
        .stage(stage1)
        .until(PGE5{})
        .run(0);   // 0->1->2->3->4->5 (stop)

    TestExecutor::free_on_device(e);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return (r == 5) ? 1 : 0;
}

extern "C" int test_pipeline_shared_state() {
    TestExecutor* e = make_pipe_exec();
    if (!e) { andes_test_free_global_allocator(); return 0; }

    device_buffer<int> state(1);
    state.fill_zero();

    auto stage1 = flow(e).transform(PIncrPtr{});
    auto stage2 = flow(e).transform(PDoublePtr{});
    pipeline(e)
        .stage(stage1)
        .stage(stage2)
        .until(PPtrGE100{})
        .run(state.data());   // mutates *state in place, same schedule -> 126

    int result = state.to_host()[0];

    TestExecutor::free_on_device(e);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return (result == 126) ? 1 : 0;
}
