// ws_launch_overhead_bench.cu — break down WorkStealingExecutor's per-launch_tasks()
// overhead vs the bulk-sync executor, and (the key question for the elastic-grid
// idea) measure how that overhead scales with resident_blocks.
//
// Method: time ONLY launch_tasks()+sync (not flow construction / future get) over
// many iterations of a TRIVIAL flow (transform->reduce on a single element), so the
// number reflects the fixed device-side per-launch cost — megakernel launch + the
// idle-spin/termination sweep for WS; one tiny round for bulk-sync. Then a LARGE
// flow (for_each(N)->transform->reduce) shows how the fixed cost amortizes at scale.
//
// If WS's trivial-flow time scales with resident_blocks, an elastic grid (spin up
// only as many blocks as the flow needs) directly attacks the small-flow loss.
//
// NOT a correctness test; prints a timing table.
#include <andes/andes.cuh>
#include <andes/core/work_stealing_executor.cuh>
#include <andes/operations/for_each.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/dims.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <chrono>

using namespace andes;

// TU-scope functors (anon-namespace + heavy templates breaks the cudafe1 stub).
struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x + 1); }
};
struct SpawnN {
    int n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(n); }
};
// Transform that writes to a global array (terminal sink, NO reduce). Keeps the
// transform from being elided and isolates the wide-run cost from the reduce's
// per-element commit() atomic.
struct AddOneWrite {
    int* out;
    int n;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const {
        if (x >= 0 && x < n) out[x] = x + 1;
        return wrap(x + 1);
    }
};

// Time avg launch_tasks()+sync (ms) for a trivial transform->reduce flow (1 element).
template<typename Exec>
static double avg_trivial_launch_ms(Exec* exec, int iters) {
    // warmup
    {
        auto h = flow(exec).transform(AddOne{}).reduce(andes::sum_reducer<int>())
                     .finalize_with_result().submit(0);
        exec->launch_tasks(); cudaDeviceSynchronize(); (void)h.get();
    }
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto h = flow(exec).transform(AddOne{}).reduce(andes::sum_reducer<int>())
                     .finalize_with_result().submit(0);
        auto t0 = std::chrono::high_resolution_clock::now();
        exec->launch_tasks();
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
        (void)h.get();
    }
    return total / iters;
}

// Time avg launch_tasks()+sync (ms) for a large for_each(N)->transform->reduce flow.
template<typename Exec>
static double avg_large_launch_ms(Exec* exec, int n, int iters, long long* out_sum) {
    long long s = 0;
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto h = flow(exec).for_each(SpawnN{n}).transform(AddOne{})
                     .reduce(andes::sum_reducer<int>())
                     .finalize_with_result().submit(0);
        auto t0 = std::chrono::high_resolution_clock::now();
        exec->launch_tasks();
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
        s = (long long)h.get();
    }
    *out_sum = s;
    return total / iters;
}

// Time avg launch_tasks()+sync (ms) for a large for_each(N)->transform->WRITE flow
// (no reduce). Isolates the wide-run path cost from the reduce's per-element atomic.
template<typename Exec>
static double avg_large_noreduce_ms(Exec* exec, int* out, int n, int iters) {
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto h = flow(exec).for_each(SpawnN{n}).transform(AddOneWrite{out, n})
                     .finalize().submit(0);
        auto t0 = std::chrono::high_resolution_clock::now();
        exec->launch_tasks();
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
        (void)h;
    }
    return total / iters;
}

int main() {
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    printf("=== ws_launch_overhead_bench  (num_sms=%d) ===\n", num_sms);

    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);

    const int kIters = 200;
    using WS = andes::WorkStealingExecutor<andes::GpuTaskBase*>;
    using BS = andes::Executor<andes::GpuTaskBase*>;

    // --- Bulk-sync reference ---
    {
        BS* bs = BS::generate_on_device(32, 100000, 100000, 1024);
        double triv = avg_trivial_launch_ms(bs, kIters);
        printf("  %-26s trivial(1 elem) launch_tasks = %8.4f ms\n", "bulk-sync", triv);
        BS::free_on_device(bs);
    }

    // --- WS at several resident_blocks settings (the elastic-grid question) ---
    const uint32_t cfgs[] = {1u, 4u, 16u, (uint32_t)num_sms, (uint32_t)(2 * num_sms)};
    for (uint32_t rb : cfgs) {
        WS* ws = WS::builder()
                     .resident_blocks(rb)
                     .ring_capacity(1u << 16)
                     .intake_capacity(1u << 21)
                     .build();
        if (!ws) { printf("  WS(resident_blocks=%u): build failed\n", rb); continue; }
        double triv = avg_trivial_launch_ms(ws, kIters);
        printf("  %-18s rb=%-5u trivial(1 elem) launch_tasks = %8.4f ms\n", "work-stealing", rb, triv);
        WS::free_on_device(ws);
    }

    // --- Amortization at scale: large for_each on both backends (default sizing) ---
    {
        const int N = 1 << 20;  // 1M elements
        long long s = 0;
        BS* bs = BS::generate_on_device(32, 4000000, 4000000, 1024);
        double bl = avg_large_launch_ms(bs, N, 10, &s);
        printf("  %-26s large(N=%d) launch_tasks = %8.4f ms (sum=%lld)\n", "bulk-sync", N, bl, s);
        BS::free_on_device(bs);
        WS* ws = WS::builder().ring_capacity(1u << 18).intake_capacity(1u << 21).build();
        double wl = avg_large_launch_ms(ws, N, 10, &s);
        printf("  %-26s large(N=%d) launch_tasks = %8.4f ms (sum=%lld)\n", "work-stealing", N, wl, s);
        WS::free_on_device(ws);
    }

    // --- A/B isolation: SAME large flow but NO reduce (transform writes to array).
    //     If WS drops to ~bulk-sync here, the reduce's per-element commit() atomic is
    //     the large-flow bottleneck (not the wide-run path itself). ---
    {
        const int N = 1 << 20;
        int* out = nullptr;
        cudaMalloc(&out, (size_t)N * sizeof(int));
        BS* bs = BS::generate_on_device(32, 4000000, 4000000, 1024);
        double bnr = avg_large_noreduce_ms(bs, out, N, 10);
        printf("  %-26s large-NOREDUCE(N=%d) launch_tasks = %8.4f ms\n", "bulk-sync", N, bnr);
        BS::free_on_device(bs);
        WS* ws = WS::builder().ring_capacity(1u << 18).intake_capacity(1u << 21).build();
        double wnr = avg_large_noreduce_ms(ws, out, N, 10);
        printf("  %-26s large-NOREDUCE(N=%d) launch_tasks = %8.4f ms\n", "work-stealing", N, wnr);
        WS::free_on_device(ws);
        cudaFree(out);
    }

    printf("=== DONE ===\n");
    return 0;
}
