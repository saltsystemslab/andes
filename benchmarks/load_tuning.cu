/**
 * @file load_tuning.cu
 * @brief Find the ideal work-per-thread for a device-thread mapped H->D pull.
 *
 * Sweeps elements-per-thread (uint4 = 16 B units) for a FIXED buffer, two ways:
 *   (A) raw grid-stride mapped-copy kernel  -> the hardware optimum, no Andes
 *   (B) Andes for_each(num_tasks) -> copy -> close  -> with framework overhead
 * The peak/plateau tells us the per-thread chunk to bake into .load()'s
 * auto-scaled for_each (num_tasks = ceil(n / (chunk * block))), so we can drop
 * the BLK parameter.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target load_tuning
 * Run:   ./benchmarks/load_tuning [MiB] [iters]
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;
using vec_t = uint4;  // 16-byte coalesced transfer unit

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static constexpr uint32_t kBlock = 256;  // fixed internal block width

__global__ void mapped_copy(const vec_t* __restrict__ src, vec_t* __restrict__ dst,
                            uint64_t n, uint64_t total_threads) {
    uint64_t gtid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    for (uint64_t i = gtid; i < n; i += total_threads) dst[i] = src[i];
}

struct CopyJob { const vec_t* src; vec_t* dst; uint64_t n; uint32_t num_tasks; };
struct SpawnGrid {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, CopyJob j) const { return DIMS<1>(j.num_tasks); }
};
struct CopyChunk {
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, CopyJob j) const {
        auto team = ctx.get_block_team();
        uint64_t gtid = j.num_tasks ? (ctx.get_coords()[0] * kBlock + team.thread_rank()) : 0;
        uint64_t stride = (uint64_t)j.num_tasks * kBlock;
        for (uint64_t i = gtid; i < j.n; i += stride) j.dst[i] = j.src[i];
        return wrap(0);
    }
};

static double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n == 0 ? 0.0 : (n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

int main(int argc, char** argv) {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    uint64_t mib   = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 256;
    int      iters = (argc > 2) ? std::atoi(argv[2]) : 20;

    uint64_t bytes = (mib << 20) & ~uint64_t(sizeof(vec_t) - 1);
    uint64_t n_vec = bytes / sizeof(vec_t);

    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("Fixed buffer: %llu MiB (%llu uint4), block=%u, iters=%d\n\n",
           (unsigned long long)mib, (unsigned long long)n_vec, kBlock, iters);

    void* h_src = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_src, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    for (uint64_t i = 0; i < bytes; ++i) ((uint8_t*)h_src)[i] = (uint8_t)(i * 131 + 7);
    vec_t* d_src = nullptr; CUDA_CHECK(cudaHostGetDevicePointer(&d_src, h_src, 0));
    vec_t* d_dst = nullptr; CUDA_CHECK(cudaMalloc(&d_dst, bytes));

    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    auto gbps = [&](double ms) { return (bytes / (ms * 1e-3)) / 1e9; };

    // ---- (A) raw kernel: sweep elements-per-thread ----
    printf("(A) raw mapped-copy kernel\n");
    printf("  %12s %14s %10s %12s\n", "vecs/thread", "total_threads", "ms", "GB/s");
    for (uint64_t ept = 1; ept <= 1024; ept *= 2) {
        uint64_t total_threads = (n_vec + ept - 1) / ept;
        total_threads = ((total_threads + kBlock - 1) / kBlock) * kBlock;  // round to block
        int grid = (int)std::min<uint64_t>(total_threads / kBlock, 1u << 20);
        if (grid < 1) grid = 1;
        std::vector<double> s;
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaEventRecord(e0));
            mapped_copy<<<grid, kBlock>>>(d_src, d_dst, n_vec, (uint64_t)grid * kBlock);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); s.push_back(ms);
        }
        double ms = median_ms(s);
        printf("  %12llu %14llu %10.3f %12.2f\n",
               (unsigned long long)ept, (unsigned long long)((uint64_t)grid * kBlock), ms, gbps(ms));
    }

    // ---- (B) Andes for_each pull: sweep num_tasks (=> vecs/thread) ----
    {
        andes::scoped_runtime rt(8ULL << 30);
        Exec* exec = Exec::builder().max_threads_per_task(1u << 31)
                         .tasks_per_queue(1u << 19).pool_blocks(512).slots_per_block(256).build();
        auto flow_t = flow(exec).for_each(SpawnGrid{}).transform(op(CopyChunk{}).block<kBlock>());

        printf("\n(B) andes for_each -> copy -> (block=%u)\n", kBlock);
        printf("  %10s %12s %14s %10s %12s\n", "num_tasks", "vecs/thread", "total_threads", "ms", "GB/s");
        for (uint32_t nt = 64; nt <= (1u << 18); nt *= 2) {
            uint64_t total_threads = (uint64_t)nt * kBlock;
            uint64_t vpt = (n_vec + total_threads - 1) / total_threads;
            CopyJob job{d_src, d_dst, n_vec, nt};
            // warm
            flow_t.finalize().submit(job); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> s;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::high_resolution_clock::now();
                flow_t.finalize().submit(job); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
                auto t1 = std::chrono::high_resolution_clock::now();
                s.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            double ms = median_ms(s);
            printf("  %10u %12llu %14llu %10.3f %12.2f\n",
                   nt, (unsigned long long)vpt, (unsigned long long)total_threads, ms, gbps(ms));
        }
    }

    CUDA_CHECK(cudaFree(d_dst)); CUDA_CHECK(cudaFreeHost(h_src));
    return 0;
}
