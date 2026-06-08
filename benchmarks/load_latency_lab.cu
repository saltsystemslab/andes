/**
 * @file load_latency_lab.cu
 * @brief Pick apart per-call latency of the device-thread load at small sizes.
 *
 * At 1 MB the H->D load is overhead-bound (fixed flow/executor cost dominates the
 * actual copy), so this isolates the contributors at 256 KB / 1 MB / 4 MB:
 *   memcpy          cudaMemcpyAsync (copy engine) baseline
 *   single_refinal  one block<256> transform task, re-finalized each call
 *   single_reuse    same, but finalize ONCE and reuse (no per-call TaskPath H2D)
 *   pull_refinal    for_each(auto) -> copy, re-finalized each call (the .load mechanism)
 *   pull_reuse      same, finalize once
 *   load_op         .load(fn) end-to-end (device_subflow inner flow + alloc + free)
 *
 * Reports median microseconds and effective GB/s over many iters.
 *
 * Build: cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target load_latency_lab
 * Run:   ./benchmarks/load_latency_lab [iters]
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
    do { cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", \
            #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(1);} \
    } while (0)

static constexpr uint32_t kBlock = 256;

// single 256-thread task: grid-stride the whole span (lowest round count)
struct SingleJob { const float* src; float* dst; uint64_t n; };
struct SingleCopy {
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, SingleJob j) const {
        auto team = ctx.get_block_team();
        for (uint64_t i = team.thread_rank(); i < j.n; i += kBlock) j.dst[i] = j.src[i];
        return wrap(0);
    }
};

// for_each pull (the .load mechanism)
struct PullJob { const float* src; float* dst; uint64_t n; uint32_t num_tasks; };
struct PullSpawn {
    template <typename Ctx> __device__ DIMS<1> operator()(Ctx& ctx, PullJob j) const { return DIMS<1>(j.num_tasks); }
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

// .load operator
struct WholeSpan {
    const float* base; uint64_t n;
    template <typename Ctx> __device__ host_span<float> operator()(Ctx& ctx, int) const {
        return host_span<float>{base, n};
    }
};
struct FreeSink {
    template <typename Ctx> __device__ CudaTuple<int> operator()(Ctx& ctx, device_span<float> sp) const {
        andes::global_free(sp.data); return wrap(0);
    }
};


static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end()); size_t n = v.size();
    return n == 0 ? 0.0 : (n & 1 ? v[n/2] : 0.5*(v[n/2-1]+v[n/2]));
}

int main(int argc, char** argv) {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    int iters = (argc > 1) ? std::atoi(argv[1]) : 100;

    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d), block=%u, iters=%d\n", prop.name, prop.major, prop.minor, kBlock, iters);

    const uint64_t kMaxBytes = 8ull << 20;
    float* h_src = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_src, kMaxBytes, cudaHostAllocMapped | cudaHostAllocPortable));
    for (uint64_t i = 0; i < kMaxBytes/sizeof(float); ++i) h_src[i] = (float)(i & 1023);
    float* d_src = nullptr; CUDA_CHECK(cudaHostGetDevicePointer(&d_src, h_src, 0));
    float* d_dst = nullptr; CUDA_CHECK(cudaMalloc(&d_dst, kMaxBytes));

    andes::scoped_runtime rt(8ULL << 30);
    Exec* exec = Exec::builder().max_threads_per_task(1u << 31)
                     .tasks_per_queue(1u << 19).pool_blocks(1024).slots_per_block(256).build();

    cudaStream_t s; CUDA_CHECK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    const uint64_t kib_sizes[] = {256, 1024, 4096};
    for (uint64_t kib : kib_sizes) {
        uint64_t bytes = kib << 10;
        uint64_t n = bytes / sizeof(float);
        uint32_t nt = load_detail::auto_num_tasks(n);
        auto us = [&](double ms){ return ms * 1e3; };
        auto gbps = [&](double ms){ return (bytes/(ms*1e-3))/1e9; };

        printf("\n=== %llu KiB (%llu floats, .load tasks=%u) ===\n",
               (unsigned long long)kib, (unsigned long long)n, nt);
        printf("  %-16s %12s %12s\n", "variant", "us", "GB/s");

        // memcpy
        { std::vector<double> v;
          CUDA_CHECK(cudaMemcpyAsync(d_dst,h_src,bytes,cudaMemcpyHostToDevice,s)); CUDA_CHECK(cudaStreamSynchronize(s));
          for (int it=0; it<iters; ++it){ CUDA_CHECK(cudaEventRecord(e0,s));
            CUDA_CHECK(cudaMemcpyAsync(d_dst,h_src,bytes,cudaMemcpyHostToDevice,s));
            CUDA_CHECK(cudaEventRecord(e1,s)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,e0,e1)); v.push_back(ms);}
          double ms=median(v); printf("  %-16s %12.1f %12.2f\n","memcpy",us(ms),gbps(ms)); }

        SingleJob sj{d_src,d_dst,n};
        PullJob   pj{d_src,d_dst,n,nt};

        auto time_loop = [&](const char* name, auto&& body){
            body(); CUDA_CHECK(cudaDeviceSynchronize());  // warm
            std::vector<double> v;
            for (int it=0; it<iters; ++it){
                auto t0=std::chrono::high_resolution_clock::now();
                body(); CUDA_CHECK(cudaDeviceSynchronize());
                auto t1=std::chrono::high_resolution_clock::now();
                v.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
            }
            double ms=median(v); printf("  %-16s %12.1f %12.2f\n",name,us(ms),gbps(ms));
        };

        // single task, re-finalize
        { auto ft = flow(exec).transform(op(SingleCopy{}).block<kBlock>());
          time_loop("single_refinal", [&]{ ft.finalize().submit(sj); exec->launch_tasks(); }); }
        // single task, reuse finalized
        { auto fin = flow(exec).transform(op(SingleCopy{}).block<kBlock>()).finalize();
          time_loop("single_reuse", [&]{ fin.submit(sj); exec->launch_tasks(); }); }
        // for_each pull, re-finalize
        { auto ft = flow(exec).for_each(PullSpawn{}).transform(op(PullCopy{}).block<kBlock>());
          time_loop("pull_refinal", [&]{ ft.finalize().submit(pj); exec->launch_tasks(); }); }
        // for_each pull, reuse finalized
        { auto fin = flow(exec).for_each(PullSpawn{}).transform(op(PullCopy{}).block<kBlock>()).finalize();
          time_loop("pull_reuse", [&]{ fin.submit(pj); exec->launch_tasks(); }); }
        // .load end-to-end — now native (transform->for_each->copy->close), re-finalize
        { auto ft = flow(exec).load(WholeSpan{d_src,n}).transform(FreeSink{});
          time_loop("load_op_refinal", [&]{ ft.finalize().submit(0); exec->launch_tasks(); }); }
        // native .load with the outer flow reused (finalize once)
        { auto fin = flow(exec).load(WholeSpan{d_src,n}).transform(FreeSink{}).finalize();
          time_loop("load_op_reuse", [&]{ fin.submit(0); exec->launch_tasks(); }); }
    }

    // === data-per-thread sweep: does fewer tasks (more bytes/thread) cut the
    // executor floor? Sweep num_tasks (=> bytes/thread), incl. the fat-thread
    // extreme (1-8 tasks), across a few small sizes. Same reuse'd for_each pull. ===
    {
        auto fin = flow(exec).for_each(PullSpawn{}).transform(op(PullCopy{}).block<kBlock>()).finalize();
        for (uint64_t bytes : {256ull << 10, 1ull << 20, 4ull << 20}) {
            uint64_t n = bytes / sizeof(float);
            printf("\n=== %llu KiB: data-per-thread sweep (reuse'd for_each pull) ===\n",
                   (unsigned long long)(bytes >> 10));
            printf("  %10s %14s %12s %12s %10s\n", "num_tasks", "threads", "bytes/thr", "us", "GB/s");
            for (uint32_t nt : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u}) {
                uint64_t threads = (uint64_t)nt * kBlock;
                PullJob pj{d_src, d_dst, n, nt};
                fin.submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());  // warm
                std::vector<double> v;
                for (int it = 0; it < iters; ++it) {
                    auto t0 = std::chrono::high_resolution_clock::now();
                    fin.submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
                    auto t1 = std::chrono::high_resolution_clock::now();
                    v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                double ms = median(v);
                printf("  %10u %14llu %12llu %12.1f %10.2f\n", nt, (unsigned long long)threads,
                       (unsigned long long)(bytes / threads), ms * 1e3, (bytes / (ms * 1e-3)) / 1e9);
            }
        }
    }

    // === attribute submit() host time vs launch_tasks()+sync (1 MiB) ===
    // submit() launches submit_with_future_kernel (a host launch memcpy doesn't
    // pay); this splits its host-return cost from the executor drain.
    {
        uint64_t bytes = 1ull << 20;
        uint64_t n = bytes / sizeof(float);
        uint32_t nt = load_detail::auto_num_tasks(n);
        auto fin = flow(exec).for_each(PullSpawn{}).transform(op(PullCopy{}).block<kBlock>()).finalize();
        PullJob pj{d_src, d_dst, n, nt};
        fin.submit(pj); exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());  // warm
        std::vector<double> vsub, vlaunch;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::high_resolution_clock::now();
            fin.submit(pj);  // host-return (async kernel launch + bookkeeping)
            auto t1 = std::chrono::high_resolution_clock::now();
            exec->launch_tasks(); CUDA_CHECK(cudaDeviceSynchronize());
            auto t2 = std::chrono::high_resolution_clock::now();
            vsub.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            vlaunch.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        printf("\n=== 1 MiB submit/launch attribution (tasks=%u) ===\n", nt);
        printf("  submit() host        : %8.1f us\n", median(vsub) * 1e3);
        printf("  launch_tasks()+sync  : %8.1f us\n", median(vlaunch) * 1e3);
        printf("  total                : %8.1f us\n", (median(vsub) + median(vlaunch)) * 1e3);
    }

    CUDA_CHECK(cudaFree(d_dst)); CUDA_CHECK(cudaFreeHost(h_src));
    return 0;
}
