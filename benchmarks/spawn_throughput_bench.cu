/**
 * @file spawn_throughput_bench.cu
 * @brief Spawn/enqueue-bound microbenchmark for the executor hot path.
 *
 * Purpose: isolate the cost of the task-spawn path — createNextTask ->
 * executor->submit -> queue.enqueue -> task_queue::add_task — so we can see
 * whether outlining the rare, register-heavy pieces of that path (e.g.
 * add_task's block-acquire slow path) improves hot-path occupancy/throughput.
 *
 * The workload deliberately does ~no user compute. Every task is a single
 * thread (block_size 1) that just forwards a payload and spawns its successor,
 * so wall time is dominated by enqueue overhead rather than by the functor.
 *
 * Two shapes:
 *   fanout        : for_each(SpawnN) -> transform(Bump)
 *                   1 -> N children, each runs one forwarding transform.
 *                   Stresses the initial bulk fan-out enqueue + N transform
 *                   continuations.
 *   pipeline      : for_each(SpawnN) -> transform -> for_each(Fwd1) ->
 *                   transform -> for_each(Fwd1) -> transform
 *                   Each for_each stage forces a non-fused queue hop, so the
 *                   whole thing does ~3*N spawns. Enqueue-dominated.
 *
 * Correctness: the final transform atomicAdds 1, so the counter must equal N
 * (each shape terminates with exactly N logical tasks reaching the last
 * transform).
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target spawn_throughput_bench
 * Run:   ./benchmarks/spawn_throughput_bench [N] [iters]
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                    __LINE__, cudaGetErrorString(_e));                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// N is forwarded through the payload so a single compiled flow works for any
// runtime N. The initial for_each fans out to N children.
struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int* counter, int n) const {
        return DIMS<1>(n);
    }
};

// 1:1 forwarding for_each — forces a non-fused queue hop without changing the
// task count, so a chain of these multiplies enqueue volume linearly.
struct Fwd1 {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int* counter, int n) const {
        return DIMS<1>(1);
    }
};

// Forwarding transform. Bumps the counter (correctness) and passes the payload
// on so downstream stages keep receiving (counter, n).
struct Bump {
    template <typename Ctx>
    __device__ CudaTuple<int*, int> operator()(Ctx& ctx, int* counter, int n) const {
        atomicAdd(counter, 1);
        return wrap(counter, n);
    }
};

static int read_counter(int* d_cnt) {
    int h = -1;
    CUDA_CHECK(cudaMemcpy(&h, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

template <typename FinalizedT>
static void bench(const char* tag, FinalizedT& fin, Exec* e, int* d_cnt, int N,
                  int iters, long long expected_counter) {
    // Warm-up (also validates correctness). expected_counter == number of
    // transform bodies executed == the throughput work-unit.
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
    fin.submit(d_cnt, N);
    e->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());
    long long got = read_counter(d_cnt);
    bool ok = (got == expected_counter);

    double best_ms = 1e30;
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
        auto t0 = std::chrono::high_resolution_clock::now();
        fin.submit(d_cnt, N);
        e->launch_tasks();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best_ms) best_ms = ms;
    }

    double mwork_per_s = (double)expected_counter / (best_ms * 1e3);  // M work-units/s
    printf("%-12s  N=%-10d  best=%9.3f ms  work=%.3g  %8.2f Mtasks/s  %s\n",
           tag, N, best_ms, (double)expected_counter, mwork_per_s,
           ok ? "OK" : "<-- COUNTER MISMATCH (got != expected)");
}

int main(int argc, char** argv) {
    int N       = (argc > 1) ? atoi(argv[1]) : 1'000'000;
    int iters   = (argc > 2) ? atoi(argv[2]) : 5;
    int pool_gb = (argc > 3) ? atoi(argv[3]) : 16;  // gallatin pool size (GiB)

    andes::scoped_runtime rt((uint64_t)pool_gb << 30);

    // All tasks are single-thread (bucket 0). Size the queue capacity and the
    // memory pool so ~a few stages' worth of N tasks are simultaneously live
    // (BSP rotates through 3 queues; give generous headroom).
    uint32_t tasks_per_queue = (uint32_t)N + 1024u;
    uint64_t slots_per_block = 1024;
    uint64_t pool_blocks     = ((uint64_t)N * 4 + slots_per_block - 1) / slots_per_block;

    // for_each(DIMS<1>(N)) spawns ONE task with n_threads_in_task=N, which is
    // enqueued into bucket next_pow2_bit(N). So max_threads_per_task must cover
    // N (up to 2^31), not just the 1-thread children. Undersizing here indexes
    // queues[] out of bounds -> illegal memory access.
    Exec* e = Exec::builder()
                  .max_threads_per_task(1u << 31)
                  .tasks_per_queue(tasks_per_queue)
                  .pool_blocks(pool_blocks)
                  .slots_per_block(slots_per_block)
                  .build();

    int* d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));

    printf("\n=== spawn throughput (enqueue-bound, single-thread tasks) ===\n");
    printf("N=%d  iters=%d  pool_blocks=%llu  slots_per_block=%llu\n\n",
           N, iters, (unsigned long long)pool_blocks,
           (unsigned long long)slots_per_block);

    {
        // 1 transform body per element -> counter == N.
        auto fin = flow(e).for_each(SpawnN{}).transform(Bump{}).finalize();
        bench("fanout", fin, e, d_cnt, N, iters, /*expected_counter=*/(long long)N);
    }
    {
        // 3 transform bodies per element -> counter == 3N.
        auto fin = flow(e)
                       .for_each(SpawnN{}).transform(Bump{})
                       .for_each(Fwd1{}).transform(Bump{})
                       .for_each(Fwd1{}).transform(Bump{})
                       .finalize();
        bench("pipeline", fin, e, d_cnt, N, iters, /*expected_counter=*/3LL * N);
    }

    CUDA_CHECK(cudaFree(d_cnt));
    return 0;
}
