// Increment 2a functional bring-up: block_size > 1 (multi-block_id) tasks on the
// work-stealing backend, run INLINE on single-warp cooperative tiles (no CDP2,
// no __syncthreads). Verifies the team/tile sync domain is correct AND that
// independent teams of different widths co-reside in one physical block and run
// concurrently without cross-talk.
//
// Does NOT use the Flow front-end. Raw GpuTaskBase-derived task kept at TU scope
// (cudafe1 anon-namespace footgun — project memory: feedback_cudafe_anon_ns).
//
// The task body mirrors how real block_size>1 operators sync: it builds
// cg::tiled_partition<BS>(this_thread_block()) (keyed off threadIdx.x, exactly
// like task_path.cuh:763 / task.cuh:766) and does a tile-wide reduction +
// cooperative write. A WRONG sync domain (tile straddling a non-BS-aligned
// threadIdx range, or a foreign team satisfying our barrier) corrupts the sum
// and/or trips the mismatch detector.

#include <andes/core/work_stealing_executor.cuh>
#include <andes/core/task_base.cuh>
#include <andes/utils/global_allocator.cuh>
#include <gpu_error/transfer.cuh>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <new>

namespace cg = cooperative_groups;
using namespace andes;

using WSExec = andes::WorkStealingExecutor<andes::GpuTaskBase*, 256>;

// ---------------------------------------------------------------------------
// Tile-cooperative task. block_size = BS, n_threads_in_task = 1 -> one logical
// task occupies one BS-lane tile. The body:
//   (1) checks block_id == tile.thread_rank() (wrong-domain detector),
//   (2) reduces block_id over the tile -> BS*(BS-1)/2 iff the domain is correct,
//   (3) tile.sync(); thread_rank 0 atomicAdds the reduction into `out`.
// out must end == n_tasks * BS*(BS-1)/2 and mismatch must end == 0.
// ---------------------------------------------------------------------------
template <uint32_t BS>
struct TileReduceTask : public andes::GpuTaskBase {
    unsigned long long* out;
    unsigned long long* mismatch;

    __host__ __device__ TileReduceTask(unsigned long long* o, unsigned long long* m)
        : andes::GpuTaskBase(/*n_threads=*/1, /*blocks=*/BS), out(o), mismatch(m) {}

    __device__ bool run(andes::smem_allocator /*allocator*/, uint32_t /*epoch_token*/,
                        uint64_t /*tid*/, uint32_t block_id) override {
        // Per-tile shared accumulator, indexed by which tile this thread is in
        // (threadIdx.x / BS). Using a tile.sync()-bracketed atomic accumulation
        // rather than cg::reduce: cg's MULTI-WARP reduce (bs>32) uses its own
        // implicit shared scratch that compute-sanitizer racecheck flags (the
        // real reduce operators likewise avoid it, doing a __syncthreads + shared
        // buffer combine). tile.sync() exercises the same team sync domain.
        __shared__ unsigned long long s_acc[256 / BS == 0 ? 1 : 256 / BS];
        auto blk  = cg::this_thread_block();
        auto tile = cg::tiled_partition<BS>(blk);
        const uint32_t my_tile = threadIdx.x / BS;

        // (1) wrong-domain detector: the megakernel must have placed this task on
        // a BS-aligned tile so block_id == tile.thread_rank().
        if ((uint32_t)tile.thread_rank() != block_id) {
            atomicAdd(mismatch, 1ull);
        }

        // (2) tile-wide reduction of block_id via tile.sync() + atomics into the
        // per-tile slot. ALL accesses to s_acc are atomic (reset/accumulate/read)
        // so racecheck sees a consistent atomic access pattern across tile.sync()
        // — a plain store or plain read of a slot other lanes atomicAdd is flagged
        // even when ordered by the tile barrier. Correct domain -> 0+1+..+(BS-1).
        if (tile.thread_rank() == 0) atomicExch(&s_acc[my_tile], 0ull);
        tile.sync();
        atomicAdd(&s_acc[my_tile], (unsigned long long)block_id);
        tile.sync();

        // (3) cooperative publish, bracketed by a tile-scoped barrier.
        if (tile.thread_rank() == 0) {
            atomicAdd(out, atomicAdd(&s_acc[my_tile], 0ull));
        }
        return false;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

// Seed kernel: allocate + submit N TileReduceTask<BS> on-device.
template <uint32_t BS>
__global__ void seed_tiles(WSExec* exec, unsigned long long* out,
                           unsigned long long* mismatch, uint32_t n_tasks) {
    if (gpu_error::get_tid() != 0) return;
    for (uint32_t i = 0; i < n_tasks; ++i) {
        void* mem = andes::global_malloc(sizeof(TileReduceTask<BS>));
        auto* t = new (mem) TileReduceTask<BS>(out, mismatch);
        exec->submit(t, /*epoch_token=*/0);
    }
}

// Concurrency-mix seed: interleave many BS=1 counter tasks with BS=WIDE tile
// tasks so independent-width teams co-reside in the same physical block. The
// BS=1 tasks just bump `out_small`; the wide tasks reduce into `out_wide`.
struct CountTask : public andes::GpuTaskBase {
    unsigned long long* counter;
    __host__ __device__ CountTask(unsigned long long* c)
        : andes::GpuTaskBase(1, 1), counter(c) {}
    __device__ bool run(andes::smem_allocator, uint32_t, uint64_t, uint32_t) override {
        atomicAdd(counter, 1ull);
        return false;
    }
    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

template <uint32_t BS>
__global__ void seed_mix(WSExec* exec, unsigned long long* out_wide,
                         unsigned long long* mismatch, unsigned long long* out_small,
                         uint32_t n_wide, uint32_t n_small) {
    if (gpu_error::get_tid() != 0) return;
    // Interleave so the ring delivers a mix to concurrent workers.
    uint32_t i = 0, j = 0;
    while (i < n_wide || j < n_small) {
        if (i < n_wide) {
            void* mem = andes::global_malloc(sizeof(TileReduceTask<BS>));
            auto* t = new (mem) TileReduceTask<BS>(out_wide, mismatch);
            exec->submit(t, 0);
            ++i;
        }
        for (int k = 0; k < 4 && j < n_small; ++k, ++j) {
            void* mem = andes::global_malloc(sizeof(CountTask));
            auto* c = new (mem) CountTask(out_small);
            exec->submit(c, 0);
        }
    }
}

static WSExec* make_exec(uint64_t cap) {
    // Phase 3a: size per-SM ring AND intake to the whole workload (no spill yet).
    WSExec* exec = WSExec::generate_on_device(/*resident_blocks=*/0,
                                              /*ring_capacity=*/cap,
                                              /*intake_capacity=*/cap);
    cudaDeviceSynchronize();
    return exec;
}

template <uint32_t BS>
static bool run_tile_case(const char* label, uint32_t n_tasks) {
    WSExec* exec = make_exec((uint64_t)n_tasks * 2ull + 1024ull);

    unsigned long long *out = nullptr, *mismatch = nullptr;
    cudaMallocManaged(&out, sizeof(unsigned long long));
    cudaMallocManaged(&mismatch, sizeof(unsigned long long));
    *out = 0ull; *mismatch = 0ull;
    cudaDeviceSynchronize();

    seed_tiles<BS><<<1, 1>>>(exec, out, mismatch, n_tasks);
    cudaDeviceSynchronize();
    exec->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long per_tile = (unsigned long long)BS * (BS - 1) / 2;
    unsigned long long expected = (unsigned long long)n_tasks * per_tile;
    bool ok = (*out == expected) && (*mismatch == 0ull);
    printf("  %-16s BS=%-4u N=%-7u -> sum=%-12llu expected=%-12llu mismatch=%-6llu [%s]\n",
           label, BS, n_tasks, *out, expected, *mismatch, ok ? "PASS" : "FAIL");

    cudaFree(out); cudaFree(mismatch);
    WSExec::free_on_device(exec);
    return ok;
}

template <uint32_t BS>
static bool run_mix_case(const char* label, uint32_t n_wide, uint32_t n_small) {
    WSExec* exec = make_exec(((uint64_t)n_wide + n_small) * 2ull + 1024ull);

    unsigned long long *out_wide = nullptr, *mismatch = nullptr, *out_small = nullptr;
    cudaMallocManaged(&out_wide, sizeof(unsigned long long));
    cudaMallocManaged(&mismatch, sizeof(unsigned long long));
    cudaMallocManaged(&out_small, sizeof(unsigned long long));
    *out_wide = 0ull; *mismatch = 0ull; *out_small = 0ull;
    cudaDeviceSynchronize();

    seed_mix<BS><<<1, 1>>>(exec, out_wide, mismatch, out_small, n_wide, n_small);
    cudaDeviceSynchronize();
    exec->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long per_tile = (unsigned long long)BS * (BS - 1) / 2;
    unsigned long long exp_wide = (unsigned long long)n_wide * per_tile;
    bool ok = (*out_wide == exp_wide) && (*mismatch == 0ull) &&
              (*out_small == (unsigned long long)n_small);
    printf("  %-16s BS=%-4u wide=%-6u small=%-7u -> wide_sum=%-10llu (exp %-10llu) "
           "small=%-8llu (exp %-8u) mismatch=%-4llu [%s]\n",
           label, BS, n_wide, n_small, *out_wide, exp_wide, *out_small, n_small,
           *mismatch, ok ? "PASS" : "FAIL");

    cudaFree(out_wide); cudaFree(mismatch); cudaFree(out_small);
    WSExec::free_on_device(exec);
    return ok;
}

int main() {
    printf("=== ws_team_test (work-stealing Phase 3c: size-class teams) ===\n");
    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();

    bool all_ok = true;
    // Single-warp tiles (bs<=32): each tile is a sub-warp cg sync domain.
    all_ok &= run_tile_case<2>("tile-2",   50000);
    all_ok &= run_tile_case<4>("tile-4",   50000);
    all_ok &= run_tile_case<8>("tile-8",   50000);
    all_ok &= run_tile_case<16>("tile-16", 50000);
    all_ok &= run_tile_case<32>("tile-32", 50000);

    // Multi-warp teams (bs in {64,128,256}): full-batch teams where every tile
    // constructs the block-collective cg::tiled_partition<bs> uniformly (real task
    // or construct-pad). 64->4 tiles, 128->2 tiles, 256->1 tile per 256-block.
    all_ok &= run_tile_case<64>("team-64",   16000);
    all_ok &= run_tile_case<128>("team-128", 12000);
    all_ok &= run_tile_case<256>("team-256",  8000);

    // Concurrency mix: wide tiles interleaved with a flood of BS=1 tasks. With
    // size-class routing each width drains its own queue, so a block fetches a
    // homogeneous wave per iteration and reconfigures across waves.
    all_ok &= run_mix_case<16>("mix-16", 20000, 200000);
    all_ok &= run_mix_case<32>("mix-32", 20000, 200000);
    all_ok &= run_mix_case<64>("mix-64", 12000, 200000);
    all_ok &= run_mix_case<128>("mix-128", 8000, 200000);
    all_ok &= run_mix_case<256>("mix-256", 4000, 200000);

    andes::free_global_allocator();
    printf("=== %s ===\n", all_ok ? "ALL PASS" : "SOME FAILED");
    return all_ok ? 0 : 1;
}
