/**
 * @file h2d_transfer_benchmark.cu
 * @brief Testbed: device-thread-driven host->device transfer vs cudaMemcpyAsync.
 *
 * Goal
 * ----
 * We want Andes device threads to *pull* host memory into a device buffer and
 * compete with `cudaMemcpyAsync` (which rides the dedicated copy engine / DMA).
 * The interesting Andes angle is that the threads doing the pull are the same
 * threads that can immediately transform/filter/reduce the data — so a pull
 * that is "merely competitive" with the copy engine is already a win once you
 * fuse compute onto it (no separate copy + kernel, no staging buffer).
 *
 * To make the comparison honest we run three contenders on the SAME pinned
 * source and the SAME device destination:
 *
 *   (1) cudaMemcpyAsync  — copy engine / DMA. The bar to beat.
 *   (2) plain CUDA kernel — SM threads read MAPPED pinned host memory over
 *                           PCIe (zero-copy) and store to the device buffer,
 *                           vectorized (uint4 = 16 B) + grid-stride. This
 *                           isolates the fundamental "SM pulls over PCIe" cost
 *                           with ZERO Andes overhead.
 *   (3) Andes flow        — for_each(grid) -> transform(copy chunk). Same
 *                           mapped pull as (2), but driven by Andes tasks, so
 *                           the delta between (2) and (3) is pure framework
 *                           (task spawn + queue hop) overhead.
 *
 * The host buffer is allocated with cudaHostAllocMapped so device code can
 * dereference its device-side alias (cudaHostGetDevicePointer). Reads issued
 * from the SMs turn into PCIe read transactions on demand.
 *
 * Build:   cmake .. -DANDES_BENCHMARKS=ON && cmake --build . --target h2d_transfer_benchmark
 * Run:     ./benchmarks/h2d_transfer_benchmark [MiB] [iters] [num_tasks]
 *   MiB       transfer size in MiB                 (default 256)
 *   iters     timed repetitions per contender      (default 20)
 *   num_tasks Andes for_each grid width (tasks)    (default 4096)
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace andes;
// Default executor: ExecutorBlockSize = 256 (the max the framework supports —
// larger CUDA blocks silently fail to launch the CDP kernels, now a
// static_assert). This caps .block<N>() at N <= 256.
using Exec = Executor<GpuTaskBase*>;

// 16-byte vectorized transfer unit. Consecutive threads touch consecutive
// uint4s, so each warp issues one 512-byte coalesced PCIe read burst.
using vec_t = uint4;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ----------------------------------------------------------------------------
// Job descriptor — passed as the flow seed and forwarded to every spawned task.
// Trivially copyable, so Andes' arg-pack machinery ships it to the device as-is.
// ----------------------------------------------------------------------------
struct CopyJob {
    const vec_t* src;          // mapped host buffer, device-side alias
    vec_t*       dst;          // device destination buffer
    uint64_t     n_vec;        // number of uint4 elements to move
    uint32_t     num_tasks;    // for_each grid width
};

// for_each: spawn `num_tasks` tasks; the seed is forwarded to each of them.
struct SpawnGrid {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, CopyJob j) const {
        return DIMS<1>(j.num_tasks);
    }
};

// transform: each task runs with BLK cooperating threads (set via .block<BLK>()).
// Global thread index = task_index * BLK + rank_in_block; grid-stride from there.
template <uint32_t BLK>
struct CopyChunk {
    template <typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, CopyJob j) const {
        auto     team   = ctx.get_block_team();
        uint64_t task   = ctx.get_coords()[0];
        uint64_t gtid   = task * BLK + team.thread_rank();
        uint64_t stride = static_cast<uint64_t>(j.num_tasks) * BLK;
        for (uint64_t i = gtid; i < j.n_vec; i += stride) {
            j.dst[i] = j.src[i];
        }
        return wrap(0);
    }
};

// ----------------------------------------------------------------------------
// Non-Andes baseline kernel: plain grid-stride mapped-memory copy.
// ----------------------------------------------------------------------------
__global__ void plain_mapped_copy(const vec_t* __restrict__ src,
                                   vec_t* __restrict__ dst, uint64_t n_vec) {
    uint64_t gtid   = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = gtid; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

// ----------------------------------------------------------------------------
// Timing / reporting helpers.
// ----------------------------------------------------------------------------
static double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n == 0 ? 0.0 : (n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

static void report(const char* name, double ms, uint64_t bytes) {
    double gbps = (bytes / (ms * 1e-3)) / 1e9;  // GB/s (10^9 B/s)
    printf("  %-34s %9.3f ms   %8.2f GB/s\n", name, ms, gbps);
}

// Verify dst == src for `bytes` and reset dst to a poison value for the next run.
static bool verify_and_reset(vec_t* d_dst, const void* h_src, uint64_t bytes,
                             std::vector<uint8_t>& scratch) {
    CUDA_CHECK(cudaMemcpy(scratch.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    bool ok = std::memcmp(scratch.data(), h_src, bytes) == 0;
    CUDA_CHECK(cudaMemset(d_dst, 0xCD, bytes));  // poison so a no-op "passes" loudly fail next verify
    return ok;
}

// ----------------------------------------------------------------------------
// Andes contender, templated on the per-task block width.
// ----------------------------------------------------------------------------
template <uint32_t BLK>
static double run_andes(Exec* exec, CopyJob job, int iters, vec_t* d_dst,
                        const void* h_src, uint64_t bytes,
                        std::vector<uint8_t>& scratch) {
    // Keep the UN-finalized flow template and re-finalize each launch.
    // launch_tasks() drains whatever is currently enqueued; new work needs a
    // fresh submission, and finalize() is what re-arms the TaskPath (reusing a
    // single finalized object only ever executes its first launch). This
    // mirrors the supported repeated-run pattern (reducer_wrapper.cu:824).
    auto flow_template = flow(exec)
        .for_each(SpawnGrid{})
        .transform(op(CopyChunk<BLK>{}).template block<BLK>());

    // Warm up (allocator paging, JIT, queue first-touch) and verify correctness.
    flow_template.finalize().submit(job);
    exec->launch_tasks();
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!verify_and_reset(d_dst, h_src, bytes, scratch)) {
        printf("  [andes BLK=%u] VERIFY FAILED\n", BLK);
        return -1.0;
    }

    std::vector<double> samples;
    samples.reserve(iters);
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::high_resolution_clock::now();
        flow_template.finalize().submit(job);
        exec->launch_tasks();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median_ms(samples);
}

int main(int argc, char** argv) {
    // Mapped (zero-copy) host allocations require this BEFORE the CUDA context
    // is created — scoped_runtime creates the context, so set the flag first.
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));

    uint64_t mib       = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 256;
    int      iters     = (argc > 2) ? std::atoi(argv[2]) : 20;
    uint32_t num_tasks = (argc > 3) ? std::strtoul(argv[3], nullptr, 10) : 4096;

    uint64_t bytes = mib * (1ull << 20);
    bytes &= ~static_cast<uint64_t>(sizeof(vec_t) - 1);  // round to 16 B
    uint64_t n_vec = bytes / sizeof(vec_t);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount);
    if (!prop.canMapHostMemory) {
        fprintf(stderr, "Device cannot map host memory; zero-copy unavailable.\n");
        return 1;
    }
    printf("Transfer: %llu MiB (%llu uint4), iters=%d, andes grid=%u tasks\n\n",
           (unsigned long long)mib, (unsigned long long)n_vec, iters, num_tasks);

    // --- Pinned + mapped host source, filled with a recognizable pattern. ---
    void* h_src = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_src, bytes,
                             cudaHostAllocMapped | cudaHostAllocPortable));
    {
        uint8_t* p = static_cast<uint8_t*>(h_src);
        for (uint64_t i = 0; i < bytes; ++i) p[i] = static_cast<uint8_t>(i * 131 + 7);
    }
    vec_t* d_src_mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_src_mapped, h_src, 0));

    // --- Device destination + host scratch for verification. ---
    vec_t* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    std::vector<uint8_t> scratch(bytes);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // ===================================================================
    // (1) cudaMemcpyAsync — copy engine / DMA.
    // ===================================================================
    {
        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreate(&s));
        // warm + verify
        CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        bool ok = verify_and_reset(d_dst, h_src, bytes, scratch);
        std::vector<double> samples;
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaEventRecord(ev0, s));
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaEventRecord(ev1, s));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(ms);
        }
        printf("(1) copy engine%s\n", ok ? "" : "  [VERIFY FAILED]");
        report("cudaMemcpyAsync", median_ms(samples), bytes);
        CUDA_CHECK(cudaStreamDestroy(s));
    }

    // ===================================================================
    // (2) plain mapped-memory copy kernel — SM-driven, no Andes.
    // ===================================================================
    {
        int blk  = 256;
        int grid = static_cast<int>(std::min<uint64_t>((n_vec + blk - 1) / blk,
                                                       prop.multiProcessorCount * 32));
        plain_mapped_copy<<<grid, blk>>>(d_src_mapped, d_dst, n_vec);
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = verify_and_reset(d_dst, h_src, bytes, scratch);
        std::vector<double> samples;
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaEventRecord(ev0));
            plain_mapped_copy<<<grid, blk>>>(d_src_mapped, d_dst, n_vec);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(ms);
        }
        printf("(2) plain mapped-copy kernel (grid=%d, blk=%d)%s\n", grid, blk,
               ok ? "" : "  [VERIFY FAILED]");
        report("SM zero-copy pull", median_ms(samples), bytes);
    }

    // ===================================================================
    // (3) Andes flow — for_each -> transform, mapped pull.
    // ===================================================================
    {
        andes::scoped_runtime rt(8ULL << 30);
        // CRITICAL: a for_each spawns ONE task group whose queue bucket is
        // chosen by total threads = fanout (num_tasks) * block_size, NOT the
        // per-task block width. The bucket index is next_pow2_bit(total) and
        // must be < n_queues, or submit() indexes queues[] out of bounds — a
        // silent illegal access in Release (the bounds assert is ANDES_DEBUG
        // only). max_threads_per_task(1<<31) gives n_queues = 32, covering any
        // num_tasks * block_size product we throw at it.
        Exec* exec = Exec::builder()
                         .max_threads_per_task(1u << 31)
                         .tasks_per_queue(std::max<uint32_t>(num_tasks + 16, 1024))
                         .pool_blocks(256)
                         .slots_per_block(256)
                         .build();

        CopyJob job{d_src_mapped, d_dst, n_vec, num_tasks};

        printf("(3) andes for_each -> transform (grid=%u tasks)\n", num_tasks);
        double m64  = run_andes<64> (exec, job, iters, d_dst, h_src, bytes, scratch);
        double m128 = run_andes<128>(exec, job, iters, d_dst, h_src, bytes, scratch);
        double m256 = run_andes<256>(exec, job, iters, d_dst, h_src, bytes, scratch);
        if (m64  > 0) report("andes pull, block<64>",  m64,  bytes);
        if (m128 > 0) report("andes pull, block<128>", m128, bytes);
        if (m256 > 0) report("andes pull, block<256>", m256, bytes);
    }  // scoped_runtime tears down the executor + allocator before we free host mem

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFreeHost(h_src));
    return 0;
}
