/**
 * @file ci_bench.cu
 * @brief Nightly CI benchmark driver: every flow operator, next to a baseline.
 *
 * Writes under <outdir> (default "bench"):
 *   ops.csv      op,family,n,elems,ms,melems_per_s,baseline,baseline_ms,pct_of_baseline,check
 *                One row per operator and size. `baseline` is the closest
 *                standard implementation of the same work (CUB, a hand-written
 *                kernel, a host launch loop, cudaMemcpy, or the fused Andes flow
 *                for no_fuse); pct_of_baseline = baseline_ms / ms * 100, so
 *                100 means parity and lower means Andes is slower. Operators
 *                with no standard equivalent (recurse, frontier,
 *                aggregate_by_key) leave the baseline empty. `check` compares
 *                the Andes output against the baseline's (ok / MISMATCH).
 *   scaling.csv  n,time_ms,geps          for_each -> transform -> reduce vs N
 *   spawn.csv    fanout,mtasks_per_s     device-side spawn rate vs fan-out
 *
 * Times are wall-clock medians of ITERS runs after one warm-up, from submit to
 * the end of launch_tasks() (what a caller waits for), and the same for the
 * baselines (temporary storage allocated outside the timed region).
 * Build under -DANDES_BENCHMARKS=ON.   Run: ./benchmarks/ci_bench [outdir]
 */
#include <andes/andes.cuh>
#include <andes/operations/load.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/scoped_runtime.cuh>

#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                        \
    do { cudaError_t _e = (call);                                               \
         if (_e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                     __LINE__, cudaGetErrorString(_e)); std::exit(1); }         \
    } while (0)

// Functors live in a named namespace (the cudafe1 stub generator breaks on
// heavy Andes templates in an anonymous one). Flows over arrays are submitted
// with the element count n; every stage after the for_each receives it.
namespace cib {

// ── data ────────────────────────────────────────────────────────────────────
struct Data {
    uint32_t* keys;     // random 32-bit keys
    uint32_t* keys16;   // random keys in [0, 65536)
    uint32_t* ones;     // 1s
    uint64_t* vals64;   // random 64-bit values (hashed)
};

__host__ __device__ inline uint32_t hash32(uint64_t i) {
    uint32_t x = (uint32_t)i * 2654435761u + 0x9e3779b9u;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// ── the for_each fan-out ────────────────────────────────────────────────────
struct SpawnN {
    template <class C> __device__ DIMS<1> operator()(C&, uint32_t n) const { return DIMS<1>(n); }
};

// ── elementwise ─────────────────────────────────────────────────────────────
struct WriteIdx {
    uint32_t* out;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); out[i] = (uint32_t)i; return wrap();
    }
};
struct MapWrite {
    const uint32_t* in; uint32_t* out;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); out[i] = in[i] * 3u + 1u; return wrap();
    }
};
struct Load64 {
    const uint64_t* in;
    template <class C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint32_t) const {
        return wrap(in[ctx.get_task_id()]);
    }
};
struct Load32 {
    const uint32_t* in;
    template <class C> __device__ CudaTuple<uint32_t> operator()(C& ctx, uint32_t) const {
        return wrap(in[ctx.get_task_id()]);
    }
};
struct IsOdd {
    template <class C> __device__ bool operator()(C&, uint64_t x) const { return (x & 1ull) != 0; }
};
struct OddOnly {   // the CUB form of filter -> reduce
    __host__ __device__ uint64_t operator()(uint64_t x) const { return (x & 1ull) ? x : 0ull; }
};
struct IsOddPred {
    __host__ __device__ bool operator()(uint64_t x) const { return (x & 1ull) != 0; }
};
__host__ __device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; return x;
}
struct Mix {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const { return wrap(mix64(x)); }
};
struct MixMix {   // CUB form of two Mix stages
    __host__ __device__ uint64_t operator()(uint64_t x) const { return mix64(mix64(x)); }
};
struct MixOne {
    __host__ __device__ uint64_t operator()(uint64_t x) const { return mix64(x); }
};
struct Id64 {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const { return wrap(x); }
};
struct Id64Scalar {
    template <class C> __device__ uint64_t operator()(C&, uint64_t x) const { return x; }
};
struct One64 {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t) const { return wrap((uint64_t)1); }
};
struct VecSizeRelease {
    uint64_t* out;
    template <class C, class V> __device__ CudaTuple<> operator()(C&, V* v) const {
        *out = (uint64_t)v->size(); v->release(); return wrap();
    }
};
struct VecSize {
    uint64_t* out;
    template <class C, class V> __device__ CudaTuple<> operator()(C&, V* v) const {
        *out = (uint64_t)v->size(); return wrap();
    }
};

// ── keyed ───────────────────────────────────────────────────────────────────
struct KeyIdx {
    const uint32_t* keys;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& ctx, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); return wrap(keys[i], (uint32_t)i);
    }
};
struct DescKeyIdx {
    const uint32_t* keys;
    template <class C> __device__ CudaTuple<desc_key<uint32_t>, uint32_t> operator()(C& ctx, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); return wrap(desc(keys[i]), (uint32_t)i);
    }
};
struct Key64 {
    const uint64_t* in;
    template <class C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint32_t) const {
        return wrap(in[ctx.get_task_id()]);
    }
};
struct KeyVal16 {
    const uint32_t* keys; const uint32_t* vals;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& ctx, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); return wrap(keys[i], vals[i]);
    }
};
struct WriteSorted {
    uint32_t* ok; uint32_t* ov;
    template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, uint32_t k, uint32_t v) const {
        ok[pos] = k; ov[pos] = v; return wrap();
    }
};
struct WriteSortedDesc {
    uint32_t* ok; uint32_t* ov;
    template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, desc_key<uint32_t> k, uint32_t v) const {
        ok[pos] = (uint32_t)k; ov[pos] = v; return wrap();
    }
};
struct WriteSorted64 {
    uint64_t* ok;
    template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, uint64_t k) const { ok[pos] = k; return wrap(); }
};
struct LessKey {
    template <class T> __device__ bool operator()(const T& a, const T& b) const { return a.template get<0>() < b.template get<0>(); }
};
struct LessU32 {   // CUB merge sort comparator
    __host__ __device__ bool operator()(uint32_t a, uint32_t b) const { return a < b; }
};
struct GreaterKey {
    template <class T> __device__ bool operator()(const T& a, const T& b) const { return a.template get<0>() > b.template get<0>(); }
};
struct WriteTop {
    uint32_t* ok;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, uint32_t k, uint32_t) const {
        ok[ctx.get_task_id()] = k; return wrap();
    }
};
struct WriteTopDesc {
    uint32_t* ok;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, desc_key<uint32_t> k, uint32_t) const {
        ok[ctx.get_task_id()] = (uint32_t)k; return wrap();
    }
};
struct WriteScan {
    uint32_t* out;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, uint32_t excl, uint32_t) const {
        out[ctx.get_task_id()] = excl; return wrap();
    }
};
struct WriteRbk {
    uint32_t* ok; uint32_t* os;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, uint32_t k, uint32_t s) const {
        ok[ctx.get_task_id()] = k; os[ctx.get_task_id()] = s; return wrap();
    }
};
struct AddU32 {
    __host__ __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a + b; }
};

// aggregate_by_key
struct TableCap {
    template <class C> __device__ DIMS<1> operator()(C&, uint32_t) const { return DIMS<1>(1u << 17); }
};
struct TableKeyVal {
    const uint32_t* keys;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& ctx, uint32_t) const {
        return wrap(keys[ctx.get_task_id()], 1u);
    }
};
struct TableDone {
    uint64_t* out;
    template <class C, class T> __device__ CudaTuple<> operator()(C&, T* t) const {
        *out = (uint64_t)t->capacity; return wrap();
    }
};

// while_loop: count each element down from (v & 7) to 0
struct Low3 {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const { return wrap(x & 7ull); }
};
struct Positive {
    template <class C> __device__ bool operator()(C&, uint64_t x) const { return x > 0; }
};
struct Dec {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const { return wrap(x - 1); }
};

// recurse / frontier: a complete binary tree of the given depth
struct TreeRecurse {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C& ctx, uint64_t depth) const {
        if (depth > 0) { ctx.subtask(TreeRecurse{}, depth - 1); ctx.subtask(TreeRecurse{}, depth - 1); }
        return wrap((uint64_t)1);
    }
};
__device__ unsigned long long g_frontier_nodes;
struct TreeFrontier {
    template <class C> __device__ CudaTuple<> operator()(C& ctx, uint32_t depth) const {
        atomicAdd(&g_frontier_nodes, 1ull);
        if (depth > 0) { ctx.spawn(depth - 1); ctx.spawn(depth - 1); }
        ctx.kill_task();
        return wrap();
    }
};
struct TreeCap {
    __device__ uint32_t operator()(uint32_t depth) const { return 1u << depth; }   // widest round
};

// wave: W generations over n cells
struct WaveTick {
    uint32_t* grid;
    template <class C> __device__ CudaTuple<> operator()(C& ctx, int gen, int) const {
        if (gen < 0) return wrap();       // the first wave runs at width 1
        grid[ctx.get_task_id()] += 1u;
        return wrap();
    }
};
struct WaveNext {
    uint32_t n;
    __device__ uint32_t operator()(int& gen, int& n_gens) const { ++gen; return gen < n_gens ? n : 0u; }
};

// load
struct PinnedSpan {
    const uint32_t* src; uint64_t n;
    template <class C> __device__ host_span<uint32_t> operator()(C&, int) const { return host_span<uint32_t>{src, n}; }
};
struct TakeAndFree {
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, device_span<uint32_t> s) const {
        const uint64_t r = (uint64_t)s.n + s.data[s.n - 1];
        andes::global_free(s.data);
        return wrap(r);
    }
};

// legacy sections (scaling / spawn)
struct SpawnP { template <class C> __device__ DIMS<1> operator()(C&, int*, int n) const { return DIMS<1>(n); } };
struct Bump   { template <class C> __device__ CudaTuple<int*, int> operator()(C&, int* c, int n) const { atomicAdd(c, 1); return wrap(c, n); } };
struct OneU64 { template <class C> __device__ CudaTuple<uint64_t> operator()(C&, int*, int) const { return wrap((uint64_t)1); } };
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

}  // namespace cib

// ── baseline kernels ────────────────────────────────────────────────────────
__global__ void k_fill(uint32_t* out, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        out[i] = (uint32_t)i;
}
__global__ void k_map(const uint32_t* in, uint32_t* out, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        out[i] = in[i] * 3u + 1u;
}
__global__ void k_init(cib::Data d, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        d.keys[i] = cib::hash32(i);
        d.keys16[i] = cib::hash32(i ^ 0x5555u) & 0xffffu;
        d.ones[i] = 1u;
        d.vals64[i] = ((uint64_t)cib::hash32(i * 3 + 1) << 32) | cib::hash32(i * 7 + 5);
    }
}
__global__ void k_countdown(const uint64_t* in, unsigned long long* count, uint64_t n) {
    unsigned long long c = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        volatile uint64_t x = in[i] & 7ull;
        while (x > 0) x = x - 1;
        c += 1;
    }
    atomicAdd(count, c);
}
__global__ void k_wave_step(uint32_t* grid, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) grid[i] += 1u;
}
static unsigned grid_for(uint64_t n) { return (unsigned)std::min<uint64_t>((n + 255) / 256, 65535); }

// ── timing ──────────────────────────────────────────────────────────────────
static constexpr int ITERS = 5;

/// Median wall-ms of run() over ITERS runs after a warm-up; setup() runs
/// before each (untimed).
static double median_ms(const std::function<void()>& setup, const std::function<void()>& run) {
    setup(); run(); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int i = 0; i < ITERS; ++i) {
        setup(); CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        run(); CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
static double median_ms(const std::function<void()>& run) { return median_ms([] {}, run); }

template <class T> static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T> static bool same(const T* a, const T* b, size_t n) {
    auto ha = to_host(a, n), hb = to_host(b, n);
    return std::memcmp(ha.data(), hb.data(), n * sizeof(T)) == 0;
}

/// CUB temporary storage, grown on demand and reused.
struct Temp {
    void* p = nullptr; size_t bytes = 0;
    void* get(size_t b) {
        if (b > bytes) { if (p) CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaMalloc(&p, b)); bytes = b; }
        return p;
    }
};

struct Row {
    std::string op, family; uint64_t n, elems; double ms;
    std::string baseline; double baseline_ms; bool ok;
};

static Exec* build_exec(long long N) {
    // One for_each(DIMS<1>(N)) task holds N threads (bucket next_pow2_bit(N));
    // size queues + pool for a few live stages of N single-thread continuations.
    uint32_t tasks_per_queue = (uint32_t)N + 1024u;
    uint64_t slots_per_block = 1024;
    uint64_t pool_blocks     = ((uint64_t)N * 4 + slots_per_block - 1) / slots_per_block;
    return Exec::builder()
        .max_threads_per_task(1u << 31)
        .tasks_per_queue(tasks_per_queue)
        .pool_blocks(pool_blocks)
        .slots_per_block(slots_per_block)
        .build();
}

int main(int argc, char** argv) {
    using namespace cib;
    std::string outdir = (argc > 1) ? argv[1] : "bench";
    // Optional op filter for local runs: ci_bench <outdir> <substring>
    const std::string only = (argc > 2) ? argv[2] : "";
    auto want = [&](const char* op) { return only.empty() || std::string(op).find(only) != std::string::npos; };

    andes::scoped_runtime rt(24ULL << 30);
    // ONE executor reused across every section. scoped_runtime frees it at
    // scope exit: calling Exec::free_on_device() ourselves would double-free.
    Exec* e = build_exec(10'000'000LL);

    const uint64_t NMAX = 1ull << 27;
    Data d{};
    CUDA_CHECK(cudaMalloc(&d.keys, NMAX * 4));
    CUDA_CHECK(cudaMalloc(&d.keys16, NMAX * 4));
    CUDA_CHECK(cudaMalloc(&d.ones, NMAX * 4));
    CUDA_CHECK(cudaMalloc(&d.vals64, NMAX * 8));
    k_init<<<grid_for(NMAX), 256>>>(d, NMAX);
    uint32_t *a32, *b32, *c32, *e32;   // outputs: Andes (a, b) and baseline (c, e)
    uint64_t *a64, *c64, *r64;
    CUDA_CHECK(cudaMalloc(&a32, NMAX * 4)); CUDA_CHECK(cudaMalloc(&b32, NMAX * 4));
    CUDA_CHECK(cudaMalloc(&c32, NMAX * 4)); CUDA_CHECK(cudaMalloc(&e32, NMAX * 4));
    CUDA_CHECK(cudaMalloc(&a64, NMAX * 8)); CUDA_CHECK(cudaMalloc(&c64, NMAX * 8));
    CUDA_CHECK(cudaMalloc(&r64, 64));
    uint64_t* m64 = nullptr;   // host-visible scalar outputs
    CUDA_CHECK(cudaMallocManaged(&m64, 8 * sizeof(uint64_t)));
    unsigned long long* cnt = nullptr; CUDA_CHECK(cudaMalloc(&cnt, 8));
    CUDA_CHECK(cudaDeviceSynchronize());
    Temp tmp;

    std::vector<Row> rows;
    auto add = [&](const char* op, const char* fam, uint64_t n, uint64_t elems, double ms,
                   const char* base, double bms, bool ok) {
        rows.push_back({op, fam, n, elems, ms, base, bms, ok});
        printf("[ci_bench] %-22s n=%-9llu %9.3f ms  %9.1f Melem/s  %s %s%s\n", op,
               (unsigned long long)n, ms, elems / (ms * 1e3),
               base[0] ? "vs" : "", base, ok ? "" : "  MISMATCH");
        fflush(stdout);
    };
    // Bulk ops (one fan-out, fused or one kernel family) run up to 2^27 so the
    // steady state shows past the fixed launch cost; ops that create a task or
    // an allocation per element run up to 2^23 (queue capacity ~10M).
    const uint64_t SIZES[] = {1ull << 20, 1ull << 22, 1ull << 23, 1ull << 24, 1ull << 27};
    auto BULK  = [](uint64_t n) { return n == (1ull << 20) || n == (1ull << 24) || n == (1ull << 27); };
    auto SMALL = [](uint64_t n) { return n <= (1ull << 23); };
    // subflow / while_loop run a nested flow per element; each registers a few
    // framework allocations that are drained only when a flow is built (registry
    // cap 65536), so ITERS+1 runs of n elements must stay well under it.
    const uint64_t TASK_SIZES[] = {1ull << 8, 1ull << 10, 1ull << 11};
    const uint32_t K = 1000;                                               // top_k

    // ── fixed cost: one element, submit to drained executor vs one launch ───
    if (want("launch_overhead")) {
        auto f = flow(e).for_each(SpawnN{}).transform(WriteIdx{a32}).finalize();
        double ms = median_ms([&] { f.submit(1u); e->launch_tasks(); });
        double bms = median_ms([&] { k_fill<<<1, 256>>>(c32, 1); });
        add("launch_overhead", "overhead", 1, 1, ms, "one kernel launch", bms, same(a32, c32, 1));
    }

    // ── elementwise ─────────────────────────────────────────────────────────
    for (uint64_t n : SIZES) {
        const uint32_t N = (uint32_t)n;
        if (BULK(n) && want("for_each")) {
            auto f = flow(e).for_each(SpawnN{}).transform(WriteIdx{a32}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            double bms = median_ms([&] { k_fill<<<grid_for(n), 256>>>(c32, n); });
            add("for_each", "elementwise", n, n, ms, "hand kernel", bms, same(a32, c32, n));
        }
        if (BULK(n) && want("transform")) {
            auto f = flow(e).for_each(SpawnN{}).transform(MapWrite{d.keys, a32}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            double bms = median_ms([&] { k_map<<<grid_for(n), 256>>>(d.keys, c32, n); });
            add("transform", "elementwise", n, n, ms, "hand kernel", bms, same(a32, c32, n));
        }
        if (BULK(n) && want("filter")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).filter(IsOdd{})
                         .reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t got = 0;
            double ms = median_ms([&] { auto h = f.submit(N); e->launch_tasks(); got = h.get(); });
            auto it = thrust::make_transform_iterator(d.vals64, OddOnly{});
            size_t tb = 0; cub::DeviceReduce::Sum(nullptr, tb, it, r64, n); void* tp = tmp.get(tb);
            double bms = median_ms([&] { cub::DeviceReduce::Sum(tp, tb, it, r64, n); });
            add("filter", "elementwise", n, n, ms, "cub::DeviceReduce", bms, got == to_host(r64, 1)[0]);
        }
        if (SMALL(n) && want("no_fuse")) {
            auto fused = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).transform(Mix{})
                             .transform(Mix{}).reduce(sum_reducer<uint64_t>()).finalize_with_result();
            auto split = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).transform(Mix{}).no_fuse()
                             .transform(Mix{}).reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t g1 = 0, g2 = 1;
            double bms = median_ms([&] { auto h = fused.submit(N); e->launch_tasks(); g1 = h.get(); });
            double ms = median_ms([&] { auto h = split.submit(N); e->launch_tasks(); g2 = h.get(); });
            add("no_fuse", "elementwise", n, n, ms, "fused flow", bms, g1 == g2);
        }
    }

    // ── reductions and collection ───────────────────────────────────────────
    for (uint64_t n : SIZES) {
        const uint32_t N = (uint32_t)n;
        if (!BULK(n) && !SMALL(n)) continue;
        size_t tb = 0; cub::DeviceReduce::Sum(nullptr, tb, d.vals64, r64, n); void* tp = tmp.get(tb);
        double cub_sum_ms = median_ms([&] { cub::DeviceReduce::Sum(tp, tb, d.vals64, r64, n); });
        const uint64_t want_sum = to_host(r64, 1)[0];
        if (BULK(n) && want("reduce")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64})
                         .reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t got = 0;
            double ms = median_ms([&] { auto h = f.submit(N); e->launch_tasks(); got = h.get(); });
            add("reduce", "reduction", n, n, ms, "cub::DeviceReduce", cub_sum_ms, got == want_sum);
        }
        if (SMALL(n) && want("deterministic_reduce")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64})
                         .deterministic_reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t got = 0;
            double ms = median_ms([&] { auto h = f.submit(N); e->launch_tasks(); got = h.get(); });
            add("deterministic_reduce", "reduction", n, n, ms, "cub::DeviceReduce", cub_sum_ms, got == want_sum);
        }
        // compaction baseline for the two aggregates
        size_t sb = 0; cub::DeviceSelect::If(nullptr, sb, d.vals64, c64, r64, n, IsOddPred{});
        void* sp = tmp.get(std::max(sb, tb));
        double sel_ms = median_ms([&] { cub::DeviceSelect::If(sp, sb, d.vals64, c64, r64, n, IsOddPred{}); });
        const uint64_t want_sel = to_host(r64, 1)[0];
        if (SMALL(n) && want("aggregate")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).filter(IsOdd{})
                         .aggregate(Id64{}).transform(VecSizeRelease{m64}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            add("aggregate", "reduction", n, n, ms, "cub::DeviceSelect", sel_ms, m64[0] == want_sel);
        }
        if (SMALL(n) && want("deterministic_aggregate")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).filter(IsOdd{})
                         .deterministic_aggregate(Id64Scalar{}).transform(VecSize{m64 + 1}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            if (m64[1] != want_sel) fprintf(stderr, "  deterministic_aggregate: got %llu want %llu\n", (unsigned long long)m64[1], (unsigned long long)want_sel);
            add("deterministic_aggregate", "reduction", n, n, ms, "cub::DeviceSelect", sel_ms, m64[1] == want_sel);
        }
        if (SMALL(n) && want("aggregate_by_key")) {
            auto f = flow(e).set_table_size(TableCap{}).for_each(SpawnN{})
                         .aggregate_by_key(TableKeyVal{d.keys16}).transform(TableDone{m64 + 2}).finalize();
            m64[2] = 0;
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            add("aggregate_by_key", "reduction", n, n, ms, "", 0.0, m64[2] > 0);
        }
    }

    // ── whole-group primitives ──────────────────────────────────────────────
    for (uint64_t n : SIZES) {
        const uint32_t N = (uint32_t)n;
        if (!BULK(n)) continue;
        if (BULK(n) && want("scan")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Load32{d.keys}).scan(sum_reducer<uint32_t>())
                         .transform(WriteScan{a32}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            size_t tb = 0; cub::DeviceScan::ExclusiveSum(nullptr, tb, d.keys, c32, n); void* tp = tmp.get(tb);
            double bms = median_ms([&] { cub::DeviceScan::ExclusiveSum(tp, tb, d.keys, c32, (int)n); });
            add("scan", "group", n, n, ms, "cub::DeviceScan", bms, same(a32, c32, n));
        }
        // radix-sort baselines: (key, index) pairs ascending / descending
        uint32_t* idx = b32;   // 0..n-1 as the values
        k_fill<<<grid_for(n), 256>>>(idx, n);
        if (BULK(n) && want("sort")) {
            auto f = flow(e).for_each(SpawnN{}).transform(KeyIdx{d.keys}).sort()
                         .transform(WriteSorted{a32, (uint32_t*)a64}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            size_t tb = 0; cub::DeviceRadixSort::SortPairs(nullptr, tb, d.keys, c32, idx, e32, (int)n);
            void* tp = tmp.get(tb);
            double bms = median_ms([&] { cub::DeviceRadixSort::SortPairs(tp, tb, d.keys, c32, idx, e32, (int)n); });
            add("sort", "group", n, n, ms, "cub::DeviceRadixSort", bms,
                same(a32, c32, n) && same((uint32_t*)a64, e32, n));
        }
        if (BULK(n) && want("sort_u64")) {
            auto f = flow(e).for_each(SpawnN{}).transform(Key64{d.vals64}).sort()
                         .transform(WriteSorted64{a64}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            size_t tb = 0; cub::DeviceRadixSort::SortKeys(nullptr, tb, d.vals64, c64, (int)n);
            void* tp = tmp.get(tb);
            double bms = median_ms([&] { cub::DeviceRadixSort::SortKeys(tp, tb, d.vals64, c64, (int)n); });
            add("sort_u64", "group", n, n, ms, "cub::DeviceRadixSort", bms, same(a64, c64, n));
        }
        if (BULK(n) && want("sort_desc")) {
            auto f = flow(e).for_each(SpawnN{}).sort(DescKeyIdx{d.keys})
                         .transform(WriteSortedDesc{a32, (uint32_t*)a64}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            size_t tb = 0; cub::DeviceRadixSort::SortPairsDescending(nullptr, tb, d.keys, c32, idx, e32, (int)n);
            void* tp = tmp.get(tb);
            double bms = median_ms([&] { cub::DeviceRadixSort::SortPairsDescending(tp, tb, d.keys, c32, idx, e32, (int)n); });
            add("sort_desc", "group", n, n, ms, "cub::DeviceRadixSort", bms,
                same(a32, c32, n) && same((uint32_t*)a64, e32, n));
        }
        if (BULK(n) && want("sort_comparator")) {
            auto f = flow(e).for_each(SpawnN{}).transform(KeyIdx{d.keys}).sort_comparator(LessKey{})
                         .transform(WriteSorted{a32, (uint32_t*)a64}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            size_t tb = 0; cub::DeviceMergeSort::SortPairs(nullptr, tb, c32, e32, (int)n, LessU32{});
            void* tp = tmp.get(tb);
            double bms = median_ms(
                [&] { CUDA_CHECK(cudaMemcpyAsync(c32, d.keys, n * 4, cudaMemcpyDeviceToDevice));
                      CUDA_CHECK(cudaMemcpyAsync(e32, idx, n * 4, cudaMemcpyDeviceToDevice)); },
                [&] { cub::DeviceMergeSort::SortPairs(tp, tb, c32, e32, (int)n, LessU32{}); });
            add("sort_comparator", "group", n, n, ms, "cub::DeviceMergeSort", bms,
                same(a32, c32, n) && same((uint32_t*)a64, e32, n));
        }
        // top_k: CUB (before CCCL 3) has no top-k; the standard route is a full sort.
        size_t tbd = 0; cub::DeviceRadixSort::SortPairsDescending(nullptr, tbd, d.keys, c32, idx, e32, (int)n);
        void* tpd = tmp.get(tbd);
        double desc_ms = median_ms([&] { cub::DeviceRadixSort::SortPairsDescending(tpd, tbd, d.keys, c32, idx, e32, (int)n); });
        if (BULK(n) && want("top_k_comparator")) {
            auto f = flow(e).for_each(SpawnN{}).transform(KeyIdx{d.keys}).top_k(K, GreaterKey{})
                         .transform(WriteTop{a32}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            add("top_k_comparator", "group", n, n, ms, "cub::DeviceRadixSort", desc_ms, same(a32, c32, K));
        }
        if (BULK(n) && want("top_k")) {
            auto f = flow(e).for_each(SpawnN{}).transform(DescKeyIdx{d.keys}).top_k(K)
                         .transform(WriteTopDesc{a32}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            add("top_k", "group", n, n, ms, "cub::DeviceRadixSort", desc_ms, same(a32, c32, K));
        }
        if (BULK(n) && want("reduce_by_key")) {
            auto f = flow(e).for_each(SpawnN{}).transform(KeyVal16{d.keys16, d.ones})
                         .reduce_by_key(sum_reducer<uint32_t>()).transform(WriteRbk{a32, (uint32_t*)a64}).finalize();
            double ms = median_ms([&] { f.submit(N); e->launch_tasks(); });
            // CUB: sort the pairs by key, then reduce runs of equal keys.
            uint32_t* sk = c32; uint32_t* sv = e32;
            uint32_t* uk = (uint32_t*)c64; uint32_t* us = (uint32_t*)c64 + NMAX;
            size_t t1 = 0, t2 = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, t1, d.keys16, sk, d.ones, sv, (int)n);
            cub::DeviceReduce::ReduceByKey(nullptr, t2, sk, uk, sv, us, (int*)r64, AddU32{}, (int)n);
            void* tp = tmp.get(std::max(t1, t2));
            double bms = median_ms([&] {
                cub::DeviceRadixSort::SortPairs(tp, t1, d.keys16, sk, d.ones, sv, (int)n);
                cub::DeviceReduce::ReduceByKey(tp, t2, sk, uk, sv, us, (int*)r64, AddU32{}, (int)n);
            });
            const int runs = (int)to_host((int*)r64, 1)[0];
            // Andes writes one (key, sum) per distinct key in key-index order: compare as sets.
            auto ak = to_host(a32, runs), as = to_host((uint32_t*)a64, runs);
            auto bk = to_host(uk, runs), bs = to_host(us, runs);
            std::vector<uint64_t> A(runs), B(runs);
            for (int i = 0; i < runs; ++i) { A[i] = ((uint64_t)ak[i] << 32) | as[i]; B[i] = ((uint64_t)bk[i] << 32) | bs[i]; }
            std::sort(A.begin(), A.end()); std::sort(B.begin(), B.end());
            add("reduce_by_key", "group", n, n, ms, "cub sort + ReduceByKey", bms, A == B);
        }
    }

    // ── nesting and control flow ────────────────────────────────────────────
    for (uint64_t n : TASK_SIZES) {
        const uint32_t N = (uint32_t)n;
        if (want("subflow")) {
            auto sub = flow(e).transform(Mix{});
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).subflow(sub)
                         .reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t got = 0;
            double ms = median_ms([&] { auto h = f.submit(N); e->launch_tasks(); got = h.get(); });
            auto it = thrust::make_transform_iterator(d.vals64, MixOne{});
            size_t tb = 0; cub::DeviceReduce::Sum(nullptr, tb, it, r64, n); void* tp = tmp.get(tb);
            double bms = median_ms([&] { cub::DeviceReduce::Sum(tp, tb, it, r64, n); });
            add("subflow", "control", n, n, ms, "cub::DeviceReduce", bms, got == to_host(r64, 1)[0]);
        }
        if (want("while_loop")) {
            auto body = flow(e).transform(Dec{});
            auto f = flow(e).for_each(SpawnN{}).transform(Load64{d.vals64}).transform(Low3{})
                         .while_loop(Positive{}, body).transform(One64{})
                         .reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t got = 0;
            double ms = median_ms([&] { auto h = f.submit(N); e->launch_tasks(); got = h.get(); });
            double bms = median_ms([&] { CUDA_CHECK(cudaMemsetAsync(cnt, 0, 8));
                                         k_countdown<<<grid_for(n), 256>>>(d.vals64, cnt, n); });
            if (got != n) fprintf(stderr, "  while_loop: got %llu want %llu\n", (unsigned long long)got, (unsigned long long)n);
            add("while_loop", "control", n, n, ms, "hand kernel", bms, got == n);
        }
    }
    for (uint32_t depth : {15u, 18u, 21u}) {
        const uint64_t nodes = (2ull << depth) - 1;
        if (want("recurse")) {
            auto f = flow(e).recurse(TreeRecurse{}).reduce(sum_reducer<uint64_t>()).finalize_with_result();
            uint64_t got = 0;
            double ms = median_ms([&] { auto h = f.submit((uint64_t)depth); e->launch_tasks(); got = h.get(); });
            add("recurse", "control", nodes, nodes, ms, "", 0.0, got == nodes);
        }
        if (want("frontier")) {
            auto f = flow(e).frontier(TreeFrontier{}, TreeCap{}).finalize();
            const unsigned long long zero = 0;
            double ms = median_ms([&] { CUDA_CHECK(cudaMemcpyToSymbol(g_frontier_nodes, &zero, 8)); },
                                  [&] { f.submit(depth); e->launch_tasks(); });
            unsigned long long got = 0; CUDA_CHECK(cudaMemcpyFromSymbol(&got, g_frontier_nodes, 8));
            add("frontier", "control", nodes, nodes, ms, "", 0.0, got == nodes);
        }
    }
    for (uint64_t n : {1ull << 16, 1ull << 20, 1ull << 22}) {
        const int W = 64;
        if (want("wave")) {
            auto f = flow(e).wave(WaveTick{a32}, WaveNext{(uint32_t)n}).finalize();
            double ms = median_ms([&] { CUDA_CHECK(cudaMemsetAsync(a32, 0, n * 4)); },
                                  [&] { f.submit(-1, W); e->launch_tasks(); });
            double bms = median_ms([&] { CUDA_CHECK(cudaMemsetAsync(c32, 0, n * 4)); },
                                   [&] { for (int g = 0; g < W; ++g) k_wave_step<<<(unsigned)((n + 255) / 256), 256>>>(c32, (uint32_t)n); });
            add("wave", "control", n, n * W, ms, "host launch loop", bms, same(a32, c32, n));
        }
    }

    // ── data movement ───────────────────────────────────────────────────────
    for (uint64_t n : {1ull << 20, 1ull << 24, 1ull << 26}) {
        if (!want("load")) break;
        uint32_t* host = nullptr; CUDA_CHECK(cudaMallocHost(&host, n * 4));
        for (uint64_t i = 0; i < n; ++i) host[i] = (uint32_t)i;
        uint32_t* dev = nullptr; CUDA_CHECK(cudaMalloc(&dev, n * 4));
        auto f = flow(e).load(PinnedSpan{host, n}).transform(TakeAndFree{}).finalize_with_result();
        uint64_t got = 0;
        double ms = median_ms([&] { auto h = f.submit(0); e->launch_tasks(); got = h.get(); });
        double bms = median_ms([&] { CUDA_CHECK(cudaMemcpyAsync(dev, host, n * 4, cudaMemcpyHostToDevice)); });
        add("load", "data", n, n, ms, "cudaMemcpy", bms, got == n + (n - 1));
        CUDA_CHECK(cudaFree(dev)); CUDA_CHECK(cudaFreeHost(host));
    }

    {
        FILE* f = fopen((outdir + "/ops.csv").c_str(), "w");
        fprintf(f, "op,family,n,elems,ms,melems_per_s,baseline,baseline_ms,pct_of_baseline,check\n");
        for (auto& r : rows) {
            const double mps = r.elems / (r.ms * 1e3);
            if (r.baseline.empty())
                fprintf(f, "%s,%s,%llu,%llu,%.4f,%.2f,,,,%s\n", r.op.c_str(), r.family.c_str(),
                        (unsigned long long)r.n, (unsigned long long)r.elems, r.ms, mps, r.ok ? "ok" : "MISMATCH");
            else
                fprintf(f, "%s,%s,%llu,%llu,%.4f,%.2f,%s,%.4f,%.1f,%s\n", r.op.c_str(), r.family.c_str(),
                        (unsigned long long)r.n, (unsigned long long)r.elems, r.ms, mps, r.baseline.c_str(),
                        r.baseline_ms, 100.0 * r.baseline_ms / r.ms, r.ok ? "ok" : "MISMATCH");
        }
        fclose(f);
        printf("[ci_bench] wrote %s/ops.csv (%zu rows)\n", outdir.c_str(), rows.size());
    }
    if (!only.empty()) { printf("[ci_bench] done (filtered)\n"); return 0; }

    // ── throughput scaling: for_each->transform->reduce vs N ────────────────
    int* d_cnt = nullptr; CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    {
        FILE* f = fopen((outdir + "/scaling.csv").c_str(), "w");
        fprintf(f, "n,time_ms,geps\n");
        const long long Ns[] = {1'000'000LL, 2'500'000LL, 5'000'000LL, 10'000'000LL};
        for (long long N : Ns) {
            auto fin = flow(e).for_each(SpawnP{}).transform(OneU64{})
                              .reduce(ReducerWrapper<SumU64>{}).finalize();
            double ms = median_ms([&] { CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(int))); },
                                  [&] { fin.submit(d_cnt, (int)N); e->launch_tasks(); });
            fprintf(f, "%lld,%.3f,%.4f\n", N, ms, (double)N / (ms * 1e6));
        }
        fclose(f);
        printf("[ci_bench] wrote %s/scaling.csv\n", outdir.c_str());
    }
    // ── spawn throughput vs fan-out (enqueue-bound fanout shape) ────────────
    {
        FILE* f = fopen((outdir + "/spawn.csv").c_str(), "w");
        fprintf(f, "fanout,mtasks_per_s\n");
        const long long Fs[] = {250'000LL, 1'000'000LL, 2'500'000LL, 10'000'000LL};
        for (long long F : Fs) {
            auto fin = flow(e).for_each(SpawnP{}).transform(Bump{}).finalize();
            double ms = median_ms([&] { CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(int))); },
                                  [&] { fin.submit(d_cnt, (int)F); e->launch_tasks(); });
            fprintf(f, "%lld,%.2f\n", F, (double)F / (ms * 1e3));
        }
        fclose(f);
        printf("[ci_bench] wrote %s/spawn.csv\n", outdir.c_str());
    }
    printf("[ci_bench] done\n");
    return 0;
}
