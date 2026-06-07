/**
 * @file load_scaling.cu
 * @brief Strong/weak scaling of the device-thread H->D load vs cudaMemcpyAsync.
 *
 * Three contenders, all moving the same mapped pinned host buffer:
 *   (M) cudaMemcpyAsync           — copy engine / DMA (baseline)
 *   (P) for_each pull (pre-alloc) — the device-thread transfer mechanism .load
 *                                   uses, into a pre-allocated dst (transfer-only)
 *   (L) .load(fn) operator        — full mid-flow operator end-to-end (device-side
 *                                   buffer alloc + device_subflow + copy + free)
 *
 * WEAK scaling: sweep transfer size; .load auto-scales its for_each thread count
 *   ∝ size (≈constant work/thread), so throughput should stay flat. Table shows
 *   GB/s and % of cudaMemcpyAsync at each size.
 * STRONG scaling: fixed 256 MiB, sweep the pull's thread count (num_tasks); shows
 *   saturation and parallel efficiency.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target load_scaling
 * Run:   ./benchmarks/load_scaling [iters]
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/load.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static constexpr uint32_t kBlock = 256;  // matches load.cuh kLoadBlock

// --- contender (P): raw device-thread for_each pull into a pre-allocated dst ---
struct PullJob { const float* src; float* dst; uint64_t n; uint32_t num_tasks; };
struct PullSpawn {
    template <typename Ctx> __device__ DIMS<1> operator()(Ctx& ctx, PullJob j) const {
        return DIMS<1>(j.num_tasks);
    }
};
struct PullCopy {
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, PullJob j) const {
        auto team = ctx.get_block_team();
        uint64_t gtid = ctx.get_coords()[0] * kBlock + team.thread_rank();
        uint64_t stride = (uint64_t)j.num_tasks * kBlock;
        for (uint64_t i = gtid; i < j.n; i += stride) j.dst[i] = j.src[i];
        return wrap(0);
    }
};

// --- contender (L): the .load(fn) operator ---
struct WholeSpan {
    const float* base; uint64_t n;
    template <typename Ctx> __device__ host_span<float> operator()(Ctx& ctx, int) const {
        return host_span<float>{base, n};
    }
};
struct FreeSink {  // consumer reclaims the loaded buffer (.load transfers ownership)
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, device_span<float> sp) const {
        andes::global_free(sp.data);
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
    int iters = (argc > 1) ? std::atoi(argv[1]) : 20;

    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs), block=%u, iters=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, kBlock, iters);

    const uint64_t kMaxBytes = 1024ull << 20;  // 1 GiB
    const uint64_t kMaxElems = kMaxBytes / sizeof(float);

    float* h_src = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_src, kMaxBytes, cudaHostAllocMapped | cudaHostAllocPortable));
    for (uint64_t i = 0; i < kMaxElems; ++i) h_src[i] = (float)(i & 1023);
    float* d_src = nullptr; CUDA_CHECK(cudaHostGetDevicePointer(&d_src, h_src, 0));
    float* d_dst = nullptr; CUDA_CHECK(cudaMalloc(&d_dst, kMaxBytes));

    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder().max_threads_per_task(1u << 31)
                     .tasks_per_queue(1u << 19).pool_blocks(1024).slots_per_block(256).build();

    cudaStream_t s; CUDA_CHECK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    auto gbps = [](uint64_t bytes, double ms) { return (bytes / (ms * 1e-3)) / 1e9; };

    // ============ WEAK / SIZE SCALING ============
    printf("\n=== weak scaling: size sweep (.load auto-scales threads) ===\n");
    printf("%8s %10s %12s %12s %12s %9s %9s\n",
           "MiB", "tasks", "memcpy", "pull", ".load", "pull/M", "load/M");
    printf("%8s %10s %12s %12s %12s %9s %9s\n",
           "", "", "GB/s", "GB/s", "GB/s", "%", "%");
    const uint64_t sizes_mib[] = {1, 4, 16, 64, 256, 1024};
    for (uint64_t mib : sizes_mib) {
        uint64_t bytes = mib << 20;
        uint64_t n = bytes / sizeof(float);
        uint32_t num_tasks = load_detail::auto_num_tasks(n);

        // (M) cudaMemcpyAsync
        std::vector<double> sm;
        CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaEventRecord(e0, s));
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaEventRecord(e1, s)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); sm.push_back(ms);
        }
        double m_ms = median_ms(sm);

        // (P) for_each pull into pre-allocated d_dst
        auto pull = flow(exec).for_each(PullSpawn{}).transform(op(PullCopy{}).block<kBlock>());
        PullJob pj{d_src, d_dst, n, num_tasks};
        pull.finalize().submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> sp;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::high_resolution_clock::now();
            pull.finalize().submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            sp.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double p_ms = median_ms(sp);

        // (L) .load(fn) end-to-end (allocates + copies + frees)
        auto ld = flow(exec).load(WholeSpan{d_src, n}).transform(FreeSink{});
        ld.finalize().submit(0); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> sl;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::high_resolution_clock::now();
            ld.finalize().submit(0); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            sl.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double l_ms = median_ms(sl);

        double mG = gbps(bytes, m_ms), pG = gbps(bytes, p_ms), lG = gbps(bytes, l_ms);
        printf("%8llu %10u %12.2f %12.2f %12.2f %9.1f %9.1f\n",
               (unsigned long long)mib, num_tasks, mG, pG, lG,
               100.0 * pG / mG, 100.0 * lG / mG);
    }

    // ============ STRONG SCALING ============
    {
        uint64_t bytes = 256ull << 20;
        uint64_t n = bytes / sizeof(float);
        printf("\n=== strong scaling: fixed %llu MiB, sweep pull thread count ===\n",
               (unsigned long long)(bytes >> 20));
        printf("%10s %14s %12s %12s %9s\n", "num_tasks", "threads", "elems/thr", "GB/s", "%peak");
        double peak = 0.0;
        std::vector<std::pair<uint32_t,double>> rows;
        for (uint32_t nt = 8; nt <= (1u << 17); nt *= 4) {
            auto pull = flow(exec).for_each(PullSpawn{}).transform(op(PullCopy{}).block<kBlock>());
            PullJob pj{d_src, d_dst, n, nt};
            pull.finalize().submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> sp;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::high_resolution_clock::now();
                pull.finalize().submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
                auto t1 = std::chrono::high_resolution_clock::now();
                sp.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            double g = gbps(bytes, median_ms(sp));
            rows.push_back({nt, g});
            peak = std::max(peak, g);
        }
        for (auto& r : rows) {
            uint64_t threads = (uint64_t)r.first * kBlock;
            printf("%10u %14llu %12llu %12.2f %9.1f\n", r.first,
                   (unsigned long long)threads,
                   (unsigned long long)((n + threads - 1) / threads),
                   r.second, 100.0 * r.second / peak);
        }
    }

    CUDA_CHECK(cudaFree(d_dst)); CUDA_CHECK(cudaFreeHost(h_src));
    return 0;
}
