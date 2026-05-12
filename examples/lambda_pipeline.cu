/**
 * @file lambda_pipeline.cu
 * @brief Smallest possible "hello world" Andes pipeline — every step a lambda.
 *
 * Spawn 100 tasks → square them → keep evens → sum. No user struct.
 *
 * Run:
 *   ./build/examples/lambda_pipeline
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <stdio.h>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

int main() {
    andes::scoped_runtime rt(8ULL << 30);   // RAII: frees on scope exit
    Exec* exec = Exec::builder()
        .max_threads_per_task(128)
        .tasks_per_queue(1000)
        .pool_capacity(6400)
        .build();

    auto handle = flow(exec)
        .for_each ([] __device__ (auto& ctx, int n)        { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int /*seed*/)
                   -> CudaTuple<int> {
            int i = static_cast<int>(ctx.get_task_id()) + 1;
            return wrap(i * i);
        })
        .filter   ([] __device__ (auto& ctx, int x)        { return (x & 1) == 0; })  // keep evens
        .reduce   (sum_reducer<int>())
        .finalize_with_result()
        .submit(100);

    exec->launch_tasks();
    cudaDeviceSynchronize();

    int sum = handle.get().get<0>();
    // Sum of squares of evens from 1..100 = 4 + 16 + 36 + ... + 10000
    // = 4 * (1^2 + 2^2 + ... + 50^2) = 4 * 50*51*101/6 = 171700
    printf("Sum of even squares in 1..100 = %d (expected 171700)\n", sum);

    Exec::free_on_device(exec);
    return (sum == 171700) ? 0 : 1;
}
