/**
 * @file lambda_custom_reducer.cu
 * @brief Build a custom reducer from three captureless functor structs.
 *
 * Computes the bitwise-OR of (1<<i) for i in 0..9, expected 0x3FF.
 *
 * Why functor structs and not lambdas? nvcc's extended `__device__` lambdas
 * are NOT default-constructible, even when captureless — this is an nvcc
 * limitation, not a C++ one. `make_reducer` invokes the callables statically
 * via `Fn{}()`, so the callable types must be default-constructible. Named
 * captureless functor structs are. For the most common reductions just use
 * `sum_reducer<T>()` / `max_reducer<T>()` / `min_reducer<T>()` instead.
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/global_allocator.cuh>
#include <stdio.h>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

namespace {
struct ZeroIdentity { __host__ __device__ uint32_t operator()() const { return 0u; } };
struct OrCombine    { __host__ __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a | b; } };
struct OrCommit     { __device__         void     operator()(uint32_t* p, uint32_t v) const { atomicOr(p, v); } };
}

int main() {
    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    Exec* exec = Exec::builder()
        .max_threads_per_task(128)
        .tasks_per_queue(1000)
        .pool_capacity(6400)
        .build();

    auto bit_or = make_reducer(ZeroIdentity{}, OrCombine{}, OrCommit{});

    auto handle = flow(exec)
        .for_each ([] __device__ (auto& ctx, int)       { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int)
                    -> CudaTuple<uint32_t>              {
            return wrap(static_cast<uint32_t>(1u << ctx.get_task_id()));
        })
        .reduce   (bit_or)
        .finalize_with_result()
        .submit(0);

    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint32_t result = handle.get().get<0>();
    printf("OR of (1<<i) for i in 0..9 = 0x%X (expected 0x3FF)\n", result);

    Exec::free_on_device(exec);
    return (result == 0x3FFu) ? 0 : 1;
}
