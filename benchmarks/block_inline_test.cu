/**
 * @file block_inline_test.cu
 * @brief Verify the inline Group-0 optimization for block_size > 1.
 *
 * A first fused group ending in for_each, with a uniform block>1 (e.g.
 * .transform().block<256>().for_each().block<256>()), must:
 *   - be inline-safe (first_group_inline_safe == true, block_size == 256),
 *   - run inline at submit with block_size threads,
 *   - have its injected BUILD_METADATA inherit the group's block size so the
 *     metadata fuses with the leading transform (run once, at block_id 0),
 *   - spawn the for_each children exactly once (not block_size times).
 *
 * Flow: transform(Pass).block<256> -> for_each(SpawnN).block<256>
 *       -> transform(EmitOne) -> reduce(Sum). Seed=N => sum == N.
 */
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/task_path.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdlib>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

#define CUDA_CHECK(call)                                                       \
    do { cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", \
            #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(1);} \
    } while (0)

struct Pass {
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(x); }
};
struct SpawnN {
    template <typename Ctx> __device__ DIMS<1> operator()(Ctx& ctx, int x) const { return DIMS<1>(x); }
};
struct EmitOne {
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const { return wrap(1); }
};
struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

int main() {
    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder().max_threads_per_task(1u << 31)
                     .tasks_per_queue(4096).pool_blocks(256).slots_per_block(256).build();

    // Compile-time: the uniform block-256 first group ending in for_each is
    // inline-safe and launches 256 threads.
    {
        Exec* d = nullptr;
        auto f = flow(d).transform(Pass{}).block<256>()
                        .for_each(SpawnN{}).block<256>()
                        .transform(EmitOne{})
                        .reduce(ReducerWrapper<SumReducer>{});
        using TP = TaskPath<decltype(f), Exec>;
        static_assert(TP::first_group_ends_with_for_each, "G0 must end with FOR_EACH");
        static_assert(TP::first_group_inline_safe, "uniform block>1 G0 ending in for_each must be inline-safe");
        static_assert(TP::first_group_block_size == 256, "inline run must launch block_size (256) threads");
    }

    const int N = 1000;
    auto h = flow(exec).transform(Pass{}).block<256>()
                       .for_each(SpawnN{}).block<256>()
                       .transform(EmitOne{})
                       .reduce(ReducerWrapper<SumReducer>{})
                       .finalize_with_result()
                       .submit(N);
    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());

    int got = h.get();
    printf("\n=== inline block>1 first group ===\n");
    printf("block<256> transform -> for_each(spawn %d) -> emit1 -> reduce(sum) = %d (expected %d)  %s\n",
           N, got, N, got == N ? "OK" : "FAIL");
    bool ok = (got == N);
    printf("RESULT: %s\n", ok ? "block>1 inline first group WORKS" : "block>1 inline BROKEN");
    return ok ? 0 : 1;
}
