#include "managed_scaleout_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// Managed (UVM) pool for the task-object heap. Sized to hold the oversubscribe
// frontier's task objects plus Gallatin overhead; may exceed VRAM — that is the
// point of the feature. Booted once for the whole binary.
static constexpr uint64_t MANAGED_HEAP_BYTES = 16ULL * 1024 * 1024 * 1024;  // 16 GiB

static void ensure_managed_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator_managed(MANAGED_HEAP_BYTES, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// Smallest power of two >= n (max_threads_per_task must be a power of two).
static uint32_t next_pow2_at_least(uint64_t n) {
    uint32_t p = 1;
    while ((uint64_t)p < n && p < (1u << 30)) p <<= 1;
    return p;
}

// Core pipeline: a for_each spawns N workers, each contributes (task_id+1); the
// reduce sums them to N*(N+1)/2. Returns true iff the reduced value is exact.
//
//  - max_threads_per_task must cover the for_each fan-out (the spawner is routed
//    by fanout x block_size), so n_queues is sized from N.
//  - scale_out(ring_bytes) puts the task-pointer pool AND every queue directory
//    in managed memory and sizes the ring to ~2.5x the frontier so it never
//    wraps (a block is live for ~2 rounds).
static bool run_managed_sum(uint64_t N) {
    ensure_managed_allocator();

    const uint32_t mttp = next_pow2_at_least(N);
    const uint64_t ring_bytes =
        (uint64_t)(2.5 * (double)N) * (uint64_t)sizeof(TestExecutor::TaskType);

    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(mttp)
        .scale_out(ring_bytes)
        .build();
    if (!executor) return false;

    auto pipeline = flow(executor)
        .for_each([N] __device__ (auto& ctx, int) -> DIMS<1> { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<uint64_t> {
            return wrap(static_cast<uint64_t>(ctx.get_task_id() + 1));
        })
        .reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    const uint64_t expected = N * (N + 1ULL) / 2ULL;
    return value == expected;
}

int test_managed_smoke() {
    // Small frontier — validates the managed allocator + managed executor
    // buffers + 64-bit pool widening end-to-end without needing spill.
    return run_managed_sum(1024ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

static double gib(uint64_t b) { return (double)b / (1024.0 * 1024.0 * 1024.0); }

int test_managed_oversubscribe() {
    ensure_managed_allocator();

    size_t freeB0 = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB0, &totalB) != cudaSuccess) return TEST_SKIP;
    printf("[oversub] device free before ballast: %.2f GiB / %.2f GiB total\n",
           gib(freeB0), gib(totalB));

    const uint64_t target_remainder = 4ULL * 1024 * 1024 * 1024;  // leave ~4 GiB device
    if ((uint64_t)freeB0 < target_remainder + (2ULL << 30)) return TEST_SKIP;  // too small

    // Greedily reserve VRAM in chunks until only ~target_remainder is free — so
    // the managed task heap MUST oversubscribe device memory and spill to host.
    // Chunked (vs one giant cudaMalloc) avoids the single-allocation failure/
    // fragmentation that would silently leave too much free and hide the spill.
    const size_t CHUNK = 4ULL * 1024 * 1024 * 1024;  // 4 GiB
    const int MAX_CHUNKS = 64;
    void* chunks[MAX_CHUNKS];
    int n_chunks = 0;
    while (n_chunks < MAX_CHUNKS) {
        size_t freeNow = 0, tmp = 0;
        cudaMemGetInfo(&freeNow, &tmp);
        if ((uint64_t)freeNow <= target_remainder) break;
        size_t want = ((uint64_t)freeNow - target_remainder > CHUNK)
                          ? CHUNK : ((uint64_t)freeNow - target_remainder);
        void* p = nullptr;
        if (cudaMalloc(&p, want) != cudaSuccess || p == nullptr) { cudaGetLastError(); break; }
        chunks[n_chunks++] = p;
    }

    size_t freeAfter = 0, tmp2 = 0;
    cudaMemGetInfo(&freeAfter, &tmp2);

    // Frontier sized so the task-object heap (~est_task_bytes each) is a few
    // times the remaining device free => guaranteed spill. Capped to fit the
    // managed pool. est_task_bytes is a conservative estimate; the printed
    // heap-vs-free line is what actually proves oversubscription.
    const uint64_t est_task_bytes = 256;
    uint64_t N = (3ULL * (uint64_t)freeAfter) / est_task_bytes;
    if (N < (1ULL << 20)) N = (1ULL << 20);
    const uint64_t max_N = (MANAGED_HEAP_BYTES / 2) / est_task_bytes;
    if (N > max_N) N = max_N;

    const uint64_t est_heap = N * est_task_bytes;
    const bool must_spill = est_heap > (uint64_t)freeAfter;
    printf("[oversub] reserved %d ballast chunk(s); device free now %.2f GiB\n",
           n_chunks, gib(freeAfter));
    printf("[oversub] N=%llu workers, est task heap %.2f GiB vs device free %.2f GiB => spill=%s\n",
           (unsigned long long)N, gib(est_heap), gib(freeAfter), must_spill ? "YES" : "no");

    bool ok = run_managed_sum(N);

    for (int i = 0; i < n_chunks; ++i) cudaFree(chunks[i]);

    // If the setup couldn't actually force oversubscription (e.g. tiny device),
    // treat correctness-without-spill as a skip rather than a false positive.
    if (ok && !must_spill) return TEST_SKIP;
    return ok ? TEST_SUCCESS : TEST_FAILURE;
}
