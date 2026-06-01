// Deterministic Billion-Event Reduction (1-bin histogram unit)
//
// Generates N pseudo-random float weights on the fly and sums them with
// `deterministic_reduce`. The fold order is fixed by the framework, so two
// runs produce the SAME sum to the last bit — even though float `+` is
// non-associative.
//
// A K-bin histogram is just this kernel run K times (one filter per bin) —
// per-bin sums are deterministic by the same argument.
//
// Run: ./deterministic_billion_histogram [n_events_in_millions]

#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>

using namespace andes;
using Exec = andes::Executor<>;

constexpr uint64_t CHUNK_SIZE = 1024;

__device__ __host__ inline uint32_t splitmix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352dU;
    x = (x ^ (x >> 15)) * 0x846ca68bU;
    return x ^ (x >> 16);
}

struct SpawnChunks {
    int n_chunks;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>((uint32_t)n_chunks);
    }
};

struct ChunkSum {
    template<typename Ctx>
    __device__ CudaTuple<float> operator()(Ctx& ctx, int) const {
        uint64_t chunk_id = ctx.get_task_id();
        uint64_t start = chunk_id * CHUNK_SIZE;
        float local = 0.0f;
        for (uint64_t i = 0; i < CHUNK_SIZE; ++i) {
            uint32_t h = splitmix((uint32_t)(start + i));
            float w = ((float)(int32_t)splitmix(h)) * (1.0f / (float)INT32_MAX);
            local += w;
        }
        return wrap(local);
    }
};

int main(int argc, char** argv) {
    int n_events_M = (argc > 1) ? atoi(argv[1]) : 100;
    uint64_t n_events = (uint64_t)n_events_M * 1'000'000ULL;
    int n_chunks = (int)((n_events + CHUNK_SIZE - 1) / CHUNK_SIZE);

    andes::scoped_runtime rt(8ULL << 30);
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    // for_each(DIMS<1>(n_chunks)) enqueues a root task whose thread count
    // is n_chunks — max_threads_per_task must cover it. Round up to pow2.
    uint32_t mtt = 1u;
    while (mtt < (uint32_t)n_chunks) mtt <<= 1;
    Exec* exec = Exec::builder()
        .max_threads_per_task(mtt)
        .tasks_per_queue((uint32_t)n_chunks + 1024)
        .pool_capacity((uint64_t)n_chunks * 4 + 1024)
        .build();

    auto pipeline = flow(exec)
        .for_each(SpawnChunks{ n_chunks })
        .transform(ChunkSum{})
        .deterministic_reduce(sum_reducer<float>());

    auto check_cuda = [](const char* tag) {
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "CUDA error at %s: %s\n", tag, cudaGetErrorString(e));
            std::exit(1);
        }
    };

    auto t0 = std::chrono::high_resolution_clock::now();
    auto h1 = pipeline.finalize_with_result().submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    check_cuda("run1");
    auto t1 = std::chrono::high_resolution_clock::now();
    float run1 = h1.get();

    auto h2 = pipeline.finalize_with_result().submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    check_cuda("run2");
    float run2 = h2.get();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double events_done = (double)n_chunks * (double)CHUNK_SIZE;
    double gevents_per_s = events_done / (ms * 1e-3) / 1e9;

    printf("Deterministic float sum: %.0f events (chunks=%d, %llu per chunk)\n",
           events_done, n_chunks, (unsigned long long)CHUNK_SIZE);
    printf("  run 1:   %.9g    %.2f ms    %.2f Gevents/s\n",
           (double)run1, ms, gevents_per_s);
    printf("  run 2:   %.9g\n", (double)run2);

    uint32_t b1, b2;
    std::memcpy(&b1, &run1, 4);
    std::memcpy(&b2, &run2, 4);
    bool bit_equal = (b1 == b2);
    printf("  bit-equal?  %s   (0x%08x  vs  0x%08x)\n",
           bit_equal ? "YES" : "NO  <-- determinism broken!", b1, b2);

    return bit_equal ? 0 : 1;
}
