// Exercises the typed_reduce_kernel / typed_run_kernel fast paths across
// the expanded set of chain shapes admitted by LastHolderIsFastReduce and
// has_close_ending (TRANSFORM + FILTER in any order before the terminal
// REDUCE or CLOSE).
//
// Each test runs at a small scale (~1k items) so the suite stays fast;
// the perf-sized exercises live in andes_benchmarks/tests/src/_typed_kernel_probe.cu.

#include "typed_kernel_chain_wrapper.h"

#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

inline void ensure_allocator_typed_kernel() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        initialized = true;
    }
}

// ============================================================================
// Functors shared across the variants.
// ============================================================================

struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint64_t n) const { return DIMS<1>((uint32_t)n); }
};

// id+1 — produces the per-task scalar value
struct InitId {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const {
        return wrap(ctx.get_task_id() + 1ULL);
    }
};

// Pure transform: v -> v (Identity-style placeholder used to grow the chain)
struct PassThrough {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const { return wrap(v); }
};

// Pure transform: v -> v * 3
struct Triple {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const { return wrap(v * 3ULL); }
};

// Filter: keep only even values
struct KeepEven {
    template <typename Ctx>
    __device__ bool operator()(Ctx&, uint64_t v) const { return (v & 1ULL) == 0ULL; }
};

struct SumReducer {
    using value_type = uint64_t;
    __host__ __device__ static value_type identity() { return 0ULL; }
    __device__ static value_type combine(value_type a, value_type b) { return a + b; }
    __device__ static void commit(value_type* addr, value_type value) {
        atomicAdd((unsigned long long*)addr, (unsigned long long)value);
    }
};

// ============================================================================
// Host oracles
// ============================================================================

static uint64_t oracle_sum_all(uint64_t n) {
    // sum (i+1) for i in [0, n) = n(n+1)/2
    return n * (n + 1ULL) / 2ULL;
}

static uint64_t oracle_sum_even_ids(uint64_t n) {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t v = i + 1ULL;
        if ((v & 1ULL) == 0ULL) s += v;
    }
    return s;
}

static uint64_t oracle_interspersed(uint64_t n) {
    // [T, F, T, T, R] = id+1 -> keep_even -> pass -> triple -> sum
    uint64_t s = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t v = i + 1ULL;
        if ((v & 1ULL) == 0ULL) s += v * 3ULL;
    }
    return s;
}

// ============================================================================
// Variants
// ============================================================================

static constexpr uint64_t N = 4096ULL;  // small enough to keep tests quick

// [T, REDUCE]
extern "C" void test_typed_kernel_transform_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor).for_each(SpawnN{}).transform(InitId{}).reduce(SumReducer{}).finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_sum_all(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, T, REDUCE]
extern "C" void test_typed_kernel_two_transforms_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})
        .transform(PassThrough{})
        .reduce(SumReducer{})
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_sum_all(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, F, REDUCE] — filter sits adjacent to the reducer
extern "C" void test_typed_kernel_transform_filter_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})
        .filter(KeepEven{})
        .reduce(SumReducer{})
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_sum_even_ids(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, F, T, T, REDUCE] — filter interspersed between transforms
extern "C" void test_typed_kernel_interspersed_filter_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})        // id+1
        .filter(KeepEven{})         // keep even
        .transform(PassThrough{})   // pass
        .transform(Triple{})        // *3
        .reduce(SumReducer{})
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_interspersed(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, T, CLOSE, T] — close-terminated fused group followed by a single
// continuation task. The continuation transform passes the close-forwarded
// value through; we use `.finalize_with_result()` on that continuation to
// read it host-side. close picks ANY alive task via CloseMetadata::
// try_finalize (atomicCAS race winner) — for this no-filter chain that's
// any logical_tid in [0, N), so the forwarded value lands in [1, N].
extern "C" void test_typed_kernel_transform_close(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})       // val = id + 1
        .transform(PassThrough{})  // val unchanged
        .close()
        .transform(PassThrough{})  // continuation — passthrough so we observe val
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    // Some alive task's val ∈ [1, N]. Race winner — any of these is valid.
    *result = (got >= 1ULL && got <= N) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, F, T, CLOSE, T] — filter before close. With the typed_run_kernel
// using CloseMetadata::try_finalize() to claim winners, FILTER + CLOSE
// works on the fast path with first-surviving-task semantics matching the
// slow path. Task 0 (v=1, odd) is filtered; some surviving task (v even,
// in [2, N]) wins close-forward.
extern "C" void test_typed_kernel_filter_close(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})        // val = id + 1
        .filter(KeepEven{})         // keep even v ∈ {2, 4, …, N}
        .transform(PassThrough{})
        .close()
        .transform(PassThrough{})   // continuation
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    // A surviving (even) val wins close-forward — got must be positive and even.
    *result = (got >= 2ULL && got <= N && (got & 1ULL) == 0ULL) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// ============================================================================
// Heavy block-cooperative close chain — reproduces the SSB "star_tile" shape:
// a block<256> prefix-sum compaction transform terminated by close<256>. Every
// other typed-chain test above is BlockSize=1; this is the only COOPERATIVE
// block close chain, and it is the register/occupancy-sensitive instantiation
// of typed_run_kernel (drives the __launch_bounds__ in task.cuh). Ends in
// .close<256>() with no continuation — the sink array is the output.
// ============================================================================

struct HeavyCtx { const int32_t* dim; int64_t* sink; uint64_t n; uint32_t nb; };

struct BlockSpawnHeavy {
    uint32_t nb;
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(nb); }
};

// Load a BS-wide tile, stage1 predicate, block-exclusive-scan the survivors,
// compact (row, carry) into shared memory, stage2 on the dense survivors, and
// scatter into the sink. Same technique as andesdb::star_tile.
struct HeavyScanBody {
    const HeavyCtx* qc;
    template <class Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, int) const {
        const int32_t* dim = qc->dim; int64_t* sink = qc->sink;
        const uint64_t n = qc->n; const uint32_t nb = qc->nb;
        __shared__ int64_t s_carry[256];
        __shared__ int32_t s_row[256];
        __shared__ int32_t sc[256];
        const int t = (int)ctx.get_block_rank();
        const uint64_t block_id = ctx.get_coords()[0];
        const uint64_t n_tiles = (n + 256 - 1) / 256;
        for (uint64_t tile = block_id; tile < n_tiles; tile += nb) {
            const uint64_t base = tile * 256, row = base + t;
            int64_t carry = 0; int pred = 0;
            if (row < n) { int32_t v = dim[row]; if (v >= 0) { carry = v; pred = 1; } }
            sc[t] = pred; __syncthreads();
            for (int off = 1; off < 256; off <<= 1) { int v = (t >= off) ? sc[t - off] : 0; __syncthreads(); sc[t] += v; __syncthreads(); }
            const int total = sc[255]; const int excl = sc[t] - pred;
            if (pred) { s_row[excl] = t; s_carry[excl] = carry; }
            __syncthreads();
            for (int d = t; d < total; d += 256) {
                const uint64_t grow = base + s_row[d];
                const int64_t key = s_carry[d] & 1023;
                const int64_t val = (int64_t)(grow & 7) + 1;
                if ((grow & 1) == 0) atomicAdd((unsigned long long*)&sink[key], (unsigned long long)val);
            }
            __syncthreads();
        }
        return wrap(0u);
    }
};

__global__ void heavy_fill_dim(int32_t* dim, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x)
        dim[i] = ((i & 1ULL) == 0ULL) ? (int32_t)(i & 1023ULL) : -1;
}

// [FOR_EACH, TRANSFORM(block<256>), CLOSE<256>] — cooperative-block close chain.
extern "C" void test_typed_kernel_block_scan_close(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    const uint64_t n = 1ULL << 16;   // 65536 rows (multiple of 8 -> deterministic sum)
    const uint32_t nb = 256;
    int32_t* dim = nullptr; int64_t* sink = nullptr;
    cudaMalloc(&dim, n * sizeof(int32_t));
    cudaMalloc(&sink, 1024 * sizeof(int64_t));
    cudaMemset(sink, 0, 1024 * sizeof(int64_t));
    heavy_fill_dim<<<256, 256>>>(dim, n);

    HeavyCtx h_qc{dim, sink, n, nb};
    HeavyCtx* d_qc = nullptr; cudaMalloc(&d_qc, sizeof(HeavyCtx));
    cudaMemcpy(d_qc, &h_qc, sizeof(HeavyCtx), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    flow(executor)
        .for_each(BlockSpawnHeavy{nb})
        .transform(op(HeavyScanBody{d_qc}).block<256>())
        .close<256>()
        .finalize()
        .submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    // Oracle: even rows survive; sink[i%1024] += (i&7)+1. Over every 8 indices
    // the 4 even vals {1,3,5,7} sum to 16, so total = (n/8)*16.
    int64_t h_sink[1024];
    cudaMemcpy(h_sink, sink, 1024 * sizeof(int64_t), cudaMemcpyDeviceToHost);
    int64_t got = 0; for (int i = 0; i < 1024; i++) got += h_sink[i];
    const int64_t want = (int64_t)(n / 8) * 16;
    *result = (got == want) ? 1 : 0;

    cudaFree(dim); cudaFree(sink); cudaFree(d_qc);
    TestExecutor::free_on_device(executor);
}

// ============================================================================
// Shared-scratch variants of the block-cooperative close chain. Identical
// compaction to HeavyScanBody, but the three scratch arrays come from the ctx
// smem APIs (smem_scratch / smem_alloc_block) instead of static __shared__.
// This is the andes-repo coverage for those APIs — they were previously only
// exercised by the external andes_database ssb bench, so the suite compiled but
// never ran them. Same oracle as BlockScanClose: sum == (n/8)*16.
//
// The three arrays total 256*8 (i64) + 256*4 (i32) + 256*4 (i32) = 4096 B, so
// the executor must reserve smem_bytes >= 4096 + 16 (header) = 4112. These
// tests pass 8192 via the generate_on_device smem override.
// ============================================================================

static constexpr uint32_t SCRATCH_SMEM_BYTES = 8192u;
static constexpr uint32_t SCRATCH_S_CARRY = 256u * sizeof(int64_t);  // 2048
static constexpr uint32_t SCRATCH_S_ROW   = 256u * sizeof(int32_t);  // 1024
static constexpr uint32_t SCRATCH_SC      = 256u * sizeof(int32_t);  // 1024

// smem_scratch(): one region carved into the three arrays (compile-time offset).
struct ScratchScanBody {
    const HeavyCtx* qc;
    template <class Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, int) const {
        const int32_t* dim = qc->dim; int64_t* sink = qc->sink;
        const uint64_t n = qc->n; const uint32_t nb = qc->nb;
        char* region = reinterpret_cast<char*>(
            ctx.smem_scratch(SCRATCH_S_CARRY + SCRATCH_S_ROW + SCRATCH_SC));
        int64_t* s_carry = reinterpret_cast<int64_t*>(region);
        int32_t* s_row   = reinterpret_cast<int32_t*>(region + SCRATCH_S_CARRY);
        int32_t* sc      = reinterpret_cast<int32_t*>(region + SCRATCH_S_CARRY + SCRATCH_S_ROW);
        const int t = (int)ctx.get_block_rank();
        const uint64_t block_id = ctx.get_coords()[0];
        const uint64_t n_tiles = (n + 256 - 1) / 256;
        for (uint64_t tile = block_id; tile < n_tiles; tile += nb) {
            const uint64_t base = tile * 256, row = base + t;
            int64_t carry = 0; int pred = 0;
            if (row < n) { int32_t v = dim[row]; if (v >= 0) { carry = v; pred = 1; } }
            sc[t] = pred; __syncthreads();
            for (int off = 1; off < 256; off <<= 1) { int v = (t >= off) ? sc[t - off] : 0; __syncthreads(); sc[t] += v; __syncthreads(); }
            const int total = sc[255]; const int excl = sc[t] - pred;
            if (pred) { s_row[excl] = t; s_carry[excl] = carry; }
            __syncthreads();
            for (int d = t; d < total; d += 256) {
                const uint64_t grow = base + s_row[d];
                const int64_t key = s_carry[d] & 1023;
                const int64_t val = (int64_t)(grow & 7) + 1;
                if ((grow & 1) == 0) atomicAdd((unsigned long long*)&sink[key], (unsigned long long)val);
            }
            __syncthreads();
        }
        return wrap(0u);
    }
};

// smem_alloc_block(): three separate block-cooperative bump allocations. Every
// thread calls each one together (the API's contract) — this is the multi-
// request path that a single smem_scratch() region can't cover.
struct AllocBlockScanBody {
    const HeavyCtx* qc;
    template <class Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, int) const {
        const int32_t* dim = qc->dim; int64_t* sink = qc->sink;
        const uint64_t n = qc->n; const uint32_t nb = qc->nb;
        int64_t* s_carry = reinterpret_cast<int64_t*>(ctx.smem_alloc_block(SCRATCH_S_CARRY));
        int32_t* s_row   = reinterpret_cast<int32_t*>(ctx.smem_alloc_block(SCRATCH_S_ROW));
        int32_t* sc      = reinterpret_cast<int32_t*>(ctx.smem_alloc_block(SCRATCH_SC));
        const int t = (int)ctx.get_block_rank();
        const uint64_t block_id = ctx.get_coords()[0];
        const uint64_t n_tiles = (n + 256 - 1) / 256;
        for (uint64_t tile = block_id; tile < n_tiles; tile += nb) {
            const uint64_t base = tile * 256, row = base + t;
            int64_t carry = 0; int pred = 0;
            if (row < n) { int32_t v = dim[row]; if (v >= 0) { carry = v; pred = 1; } }
            sc[t] = pred; __syncthreads();
            for (int off = 1; off < 256; off <<= 1) { int v = (t >= off) ? sc[t - off] : 0; __syncthreads(); sc[t] += v; __syncthreads(); }
            const int total = sc[255]; const int excl = sc[t] - pred;
            if (pred) { s_row[excl] = t; s_carry[excl] = carry; }
            __syncthreads();
            for (int d = t; d < total; d += 256) {
                const uint64_t grow = base + s_row[d];
                const int64_t key = s_carry[d] & 1023;
                const int64_t val = (int64_t)(grow & 7) + 1;
                if ((grow & 1) == 0) atomicAdd((unsigned long long*)&sink[key], (unsigned long long)val);
            }
            __syncthreads();
        }
        return wrap(0u);
    }
};

// Shared setup/verify for the two shared-scratch tests (see BlockScanClose).
template <typename Body>
static int run_scratch_scan_close() {
    ensure_allocator_typed_kernel();
    TestExecutor* executor =
        TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024, SCRATCH_SMEM_BYTES);

    const uint64_t n = 1ULL << 16;
    const uint32_t nb = 256;
    int32_t* dim = nullptr; int64_t* sink = nullptr;
    cudaMalloc(&dim, n * sizeof(int32_t));
    cudaMalloc(&sink, 1024 * sizeof(int64_t));
    cudaMemset(sink, 0, 1024 * sizeof(int64_t));
    heavy_fill_dim<<<256, 256>>>(dim, n);

    HeavyCtx h_qc{dim, sink, n, nb};
    HeavyCtx* d_qc = nullptr; cudaMalloc(&d_qc, sizeof(HeavyCtx));
    cudaMemcpy(d_qc, &h_qc, sizeof(HeavyCtx), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    // Body is a template parameter here, so op(Body{...}) is a dependent type:
    // .block<256>()/.close<256>() need the `template` disambiguator (unlike the
    // concrete-type BlockScanClose test above).
    flow(executor)
        .for_each(BlockSpawnHeavy{nb})
        .transform(op(Body{d_qc}).template block<256>())
        .template close<256>()
        .finalize()
        .submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int64_t h_sink[1024];
    cudaMemcpy(h_sink, sink, 1024 * sizeof(int64_t), cudaMemcpyDeviceToHost);
    int64_t got = 0; for (int i = 0; i < 1024; i++) got += h_sink[i];
    const int64_t want = (int64_t)(n / 8) * 16;
    int ok = (got == want) ? 1 : 0;

    cudaFree(dim); cudaFree(sink); cudaFree(d_qc);
    TestExecutor::free_on_device(executor);
    return ok;
}

extern "C" void test_typed_kernel_smem_scratch_close(int* result) {
    *result = run_scratch_scan_close<ScratchScanBody>();
}

extern "C" void test_typed_kernel_smem_alloc_block_close(int* result) {
    *result = run_scratch_scan_close<AllocBlockScanBody>();
}

// ============================================================================
// .smem<N>() coverage — the per-flow declared dynamic-smem size that sizes the
// typed-kernel launch reservation + allocator capacity (holder_chain.cuh::
// flow_smem_unset). See andes_database/TYPED_RUN_KERNEL_OPT.md: launching a
// smem-free typed kernel with 0 dynamic smem is the only way to reach full CDP2
// occupancy (8/8 on sm_90); reserving even unused smem caps a device-launched
// grid at <=7 blocks/SM.
// ============================================================================

// (1) smem-FREE [T, T, CLOSE, T] launched with .smem<0>(): none of these
// functors call ctx.allocate(), so 0 dynamic smem is correct AND recovers full
// occupancy. Same close-forward oracle as test_typed_kernel_transform_close.
extern "C" void test_typed_kernel_transform_close_smem0(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})
        .transform(PassThrough{})
        .close()
        .transform(PassThrough{})
        .smem<0>()                 // <-- declare smem-free: launch with 0 dyn smem
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    *result = (got >= 1ULL && got <= N) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// (2) smem-USING cooperative scratch scan launched with .smem<8192>() on an
// executor whose DEFAULT smem (4096) is too small for the 4112B scratch
// (2048+1024+1024 + 16 header). If the .smem<N>() override drives BOTH the
// launch reservation and the allocator capacity above the executor default the
// scratch fits and the sum is exact; otherwise the allocator (cap 4080) traps
// via smem_allocate_failed and the sum is wrong. Proves the override wins.
extern "C" void test_typed_kernel_smem_scratch_close_declared(int* result) {
    ensure_allocator_typed_kernel();
    // NOTE: default smem (no 5th arg) => executor->smem_bytes == 4096 < 4112.
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    const uint64_t n = 1ULL << 16;
    const uint32_t nb = 256;
    int32_t* dim = nullptr; int64_t* sink = nullptr;
    cudaMalloc(&dim, n * sizeof(int32_t));
    cudaMalloc(&sink, 1024 * sizeof(int64_t));
    cudaMemset(sink, 0, 1024 * sizeof(int64_t));
    heavy_fill_dim<<<256, 256>>>(dim, n);

    HeavyCtx h_qc{dim, sink, n, nb};
    HeavyCtx* d_qc = nullptr; cudaMalloc(&d_qc, sizeof(HeavyCtx));
    cudaMemcpy(d_qc, &h_qc, sizeof(HeavyCtx), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    flow(executor)
        .for_each(BlockSpawnHeavy{nb})
        .transform(op(ScratchScanBody{d_qc}).block<256>())
        .close<256>()
        .smem<SCRATCH_SMEM_BYTES>()   // 8192 — overrides the too-small executor default
        .finalize()
        .submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int64_t h_sink[1024];
    cudaMemcpy(h_sink, sink, 1024 * sizeof(int64_t), cudaMemcpyDeviceToHost);
    int64_t got = 0; for (int i = 0; i < 1024; i++) got += h_sink[i];
    const int64_t want = (int64_t)(n / 8) * 16;
    *result = (got == want) ? 1 : 0;

    cudaFree(dim); cudaFree(sink); cudaFree(d_qc);
    TestExecutor::free_on_device(executor);
}

// ---------------------------------------------------------------------------
// ANDES_STAGE_CHAIN stress: long chains of typed for_each -> transform -> close
// stages (each link is a tail-launched continuation) and many chains at once
// (each link must win a per-round inline-launch budget slot, else it takes the
// queued path). Every stage adds 1 and spawns that many tasks, so the final
// value proves each stage ran exactly once, in order.
// ---------------------------------------------------------------------------
struct ChainInc {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t n) const { return wrap(n + 1ULL); }
};
#define TK_CHAIN_STAGE .for_each(SpawnN{}).transform(ChainInc{}).close()
#define TK_CHAIN_4 TK_CHAIN_STAGE TK_CHAIN_STAGE TK_CHAIN_STAGE TK_CHAIN_STAGE
#define TK_CHAIN_8 TK_CHAIN_4 TK_CHAIN_4

extern "C" void test_typed_kernel_long_stage_chain(int* result) {
    ensure_allocator_typed_kernel();
    *result = 0;
    TestExecutor* executor = TestExecutor::builder().max_threads_per_task(1u << 20).build();
    auto f = flow(executor) TK_CHAIN_8 TK_CHAIN_8 .finalize_with_result();   // 16 stages (24 hits a
                                                                             // front-end compile-time cliff: 16 = 45 s, 24 > 30 min)
    const uint64_t start = 1000;
    auto h = f.submit(start);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    const uint64_t got = h.get();
    if (got == start + 16) *result = 1;
    else printf("long stage chain: got %llu, expected %llu\n", (unsigned long long)got, (unsigned long long)(start + 16));
    TestExecutor::free_on_device(executor);
}

extern "C" void test_typed_kernel_many_concurrent_chains(int* result) {
    ensure_allocator_typed_kernel();
    *result = 0;
    TestExecutor* executor = TestExecutor::builder().max_threads_per_task(1u << 20).build();
    auto f = flow(executor) TK_CHAIN_8 .finalize_with_result();
    constexpr int K = 256;   // far more concurrent chains than ANDES_INLINE_SPAWN_BUDGET
    using handle_t = decltype(f.submit((uint64_t)0));
    handle_t* hs = static_cast<handle_t*>(::operator new(sizeof(handle_t) * K));
    for (int i = 0; i < K; ++i) new (&hs[i]) handle_t(f.submit((uint64_t)(100 + i)));
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int ok = 0, bad = 0;
    for (int i = 0; i < K; ++i) {
        const uint64_t got = hs[i].get();
        if (got == (uint64_t)(100 + i + 8)) ++ok;
        else if (bad++ < 8) printf("concurrent chain %d: got %llu, expected %d\n", i, (unsigned long long)got, 100 + i + 8);
        hs[i].~handle_t();
    }
    ::operator delete(hs);
    if (ok == K) *result = 1;
    else printf("many concurrent chains: %d/%d correct\n", ok, K);
    TestExecutor::free_on_device(executor);
}

// Regression (elided close metadata on the QUEUED path): a single-stage
// for_each -> transform -> close whose continuation is the terminal passthrough.
// Once the per-round inline budget is spent, stages run from the queue through
// the generic CLOSE, which used to read "null metadata + terminal passthrough"
// as "no consumer" and drop the result (handles read back 0).
extern "C" void test_typed_kernel_many_concurrent_single_stage(int* result) {
    ensure_allocator_typed_kernel();
    *result = 0;
    TestExecutor* executor = TestExecutor::builder().max_threads_per_task(1u << 20).build();
    auto f = flow(executor) TK_CHAIN_STAGE .finalize_with_result();
    constexpr int K = 256;
    using handle_t = decltype(f.submit((uint64_t)0));
    handle_t* hs = static_cast<handle_t*>(::operator new(sizeof(handle_t) * K));
    for (int i = 0; i < K; ++i) new (&hs[i]) handle_t(f.submit((uint64_t)(100 + i)));
    executor->launch_tasks();
    cudaDeviceSynchronize();
    int ok = 0, bad = 0;
    for (int i = 0; i < K; ++i) {
        const uint64_t got = hs[i].get();
        if (got == (uint64_t)(100 + i + 1)) ++ok;
        else if (bad++ < 8) printf("single-stage chain %d: got %llu, expected %d\n", i, (unsigned long long)got, 100 + i + 1);
        hs[i].~handle_t();
    }
    ::operator delete(hs);
    if (ok == K) *result = 1;
    else printf("many concurrent single-stage flows: %d/%d correct\n", ok, K);
    TestExecutor::free_on_device(executor);
}
