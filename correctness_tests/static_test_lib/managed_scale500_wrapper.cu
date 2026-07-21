#include "managed_scale500_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// ---------------------------------------------------------------------------
// Payload-inflated recurse task. Each recurse node carries ~1 KiB of state in
// its argument, so a binary tree reaches a 500 GB working set with a tractable
// node count (~hundreds of millions) rather than billions of tiny tasks. The
// arg is copied (written) on every ctx.subtask spawn, so the memory is really
// allocated and backed — which is what forces the UVM spill to host RAM.
// ---------------------------------------------------------------------------
static constexpr int PAD_WORDS = 248;  // ForkArg = 8 + 248*8 = 1992 B (~2 KiB)

struct ForkArg {
    uint64_t depth;
    uint64_t pad[PAD_WORDS];
};

// Binary fork to `depth`; each node contributes 1. Total nodes = 2^(depth+1)-1.
// The ~2 KiB arg is copied (written) into each child task on spawn, so the task
// heap is genuinely backed — which is what forces the UVM spill to host RAM.
// We mutate the by-value param in place (no second local copy) to keep the
// device-stack frame small; both children get the decremented arg.
struct ForkRecurse {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, ForkArg a) const {
        if (a.depth > 0) {
            a.depth -= 1;
            a.pad[0] = a.depth;  // touch payload so it isn't elided
            ctx.subtask(ForkRecurse{}, a);
            ctx.subtask(ForkRecurse{}, a);
        }
        return wrap((uint64_t)1);
    }
};

struct ReturnOneU64 {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const {
        return wrap((uint64_t)1);
    }
};

struct SumU64Recurse {
    uint64_t state;
    uint32_t finalized_flag;
    __device__ SumU64Recurse() : state(0), finalized_flag(0) {}
    __device__ static constexpr uint64_t default_value() { return 0; }
    template <typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t value) {
        return atomicAdd((unsigned long long*)&state, (unsigned long long)value);
    }
    __device__ bool try_finalize() { return atomicCAS(&finalized_flag, 0u, 1u) == 0; }
    __device__ uint64_t get_result() const { return state; }
};

// Host-overflow probe: isolates whether Gallatin's host_only (pinned-mapped)
// pool works on this GPU, independent of the executor. Stages recorded in
// `stage` (pinned host, so the last value survives even if a later stage
// faults): 1=alloc non-null, 2=plain device write to host-mapped, 3=read-back
// ok, 4=DEVICE-SCOPE ATOMIC on host-mapped succeeded. -1=alloc null,
// -2=read-back mismatch. If sync reports illegal access with stage==3, a
// device-scope atomic on host-mapped memory is the fault.
static __global__ void host_overflow_probe_kernel(volatile int* stage, volatile unsigned int* val) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    *stage = 0; __threadfence_system();
    unsigned int* p = (unsigned int*)andes::global_malloc_host(256);
    if (p == nullptr) { *stage = -1; __threadfence_system(); return; }
    *stage = 1; __threadfence_system();
    p[0] = 0xABCDu; __threadfence_system();
    *stage = 2; __threadfence_system();
    if (p[0] != 0xABCDu) { *stage = -2; __threadfence_system(); return; }
    *stage = 3; __threadfence_system();
    atomicAdd(p, 1u);                 // device-scope atomic on host-mapped memory
    __threadfence_system();
    *stage = 4; __threadfence_system();  // atomic ok
    // Ownership routing: the DEVICE pool must report it does NOT own this host
    // pointer (else the routed global_free below would device-free a host ptr).
    bool dev_owns = andes::global_gallatin_singleton::instance()->owns_allocation((void*)p);
    *val = dev_owns ? 0xDEADu : 0x600Du;
    *stage = 5; __threadfence_system();
    // Exercise the ROUTED free — what the executor uses to free spilled tasks.
    andes::global_free((void*)p);
    *stage = 6; __threadfence_system();  // routed free of a host ptr succeeded
}

// Device-exhaust probe: does the device_only Gallatin pool return null cleanly
// when full, or crash (the suspected sm_120 full-pool fault)? Allocates the
// recurse size class (4096 B) until global_malloc returns null. done=1 means a
// clean null was reached after `count` allocs; if the kernel faults mid-loop
// (sync reports illegal access with done=0) the device pool crashed on fill.
static __global__ void device_exhaust_probe_kernel(volatile int* done, volatile unsigned long long* count) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    *done = 0; *count = 0; __threadfence_system();
    unsigned long long n = 0;
    while (n < (16ULL << 20)) {                 // cap 16M allocs
        void* p = andes::global_malloc(4096);   // device-only path (recurse size class)
        if (p == nullptr) break;
        ++n;
        if ((n & 0xFFFFFULL) == 0) { *count = n; __threadfence_system(); }
    }
    *count = n; __threadfence_system();
    *done = 1; __threadfence_system();
}

// CDP probe: the executor processes tasks in CDP *child* kernels (device-
// launched). Does a CDP child kernel read/write/atomic a HOST-mapped allocation
// (as it would a spilled task)? The top-level host-pool probe passed, but CDP
// children may access host-mapped memory differently. flag=expected => ok.
static __global__ void cdp_child_rw(unsigned int* p, volatile int* flag) {
    unsigned int v = p[0];      // read host-mapped from a CDP child
    p[0] = v + 1;               // write
    atomicAdd(p, 1u);           // device-scope atomic
    *flag = (int)p[0];
    __threadfence_system();
}
static __global__ void cdp_probe_kernel(volatile int* dflag, volatile int* hflag) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned int* dp = (unsigned int*)andes::global_malloc(4096);        // device task
    if (dp) { dp[0] = 10u; __threadfence(); cdp_child_rw<<<1,1,0,cudaStreamFireAndForget>>>(dp, dflag); }
    unsigned int* hp = (unsigned int*)andes::global_malloc_host(4096);   // host (spilled) task
    if (hp) { hp[0] = 20u; __threadfence_system(); cdp_child_rw<<<1,1,0,cudaStreamFireAndForget>>>(hp, hflag); }
}

// Parallel host-exhaust probe: the recursion does MILLIONS of CONCURRENT
// global_malloc_host calls; all prior probes were single-threaded. This
// hammers the host_only pool from a big grid to expose a concurrency/scale
// fault. done=1 => completed without a fault after `count` allocs.
static __global__ void host_parallel_alloc_kernel(volatile unsigned long long* count, volatile int* done) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 32; ++i) {
        void* p = andes::global_malloc_host(4096);   // host pool, concurrent
        if (p == nullptr) break;
        ((volatile char*)p)[0] = (char)(tid + i);    // touch
        atomicAdd((unsigned long long*)count, 1ULL);
    }
    if (tid == 0) { *done = 1; __threadfence_system(); }
}

// Parallel DEVICE-exhaust probe: the single-thread device_exhaust_probe_kernel
// reaches a clean null, but the recursion fills the device pool from MILLIONS
// of CONCURRENT global_malloc calls right as it saturates — exactly the sm_120
// Gallatin regime this project has repeatedly seen fault (torn ring reads /
// dispense-into-deregistered-segment under concurrent near-full allocation).
// This hammers the device_only pool from a big grid to expose that. done=1 =>
// completed without a fault after `count` allocs; a fault (sync=illegal access,
// done=0) confirms the device pool crashes on concurrent fill — which is the
// two-tier spill crash (spill begins precisely when the device pool saturates).
static __global__ void device_parallel_alloc_kernel(volatile unsigned long long* count, volatile int* done) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 64; ++i) {
        void* p = andes::global_malloc(4096);   // device pool, concurrent near-full
        if (p == nullptr) break;
        ((volatile char*)p)[0] = (char)(tid + i);
        atomicAdd((unsigned long long*)count, 1ULL);
    }
    if (tid == 0) { *done = 1; __threadfence_system(); }
}

// ---------------------------------------------------------------------------
// Host helpers.
// ---------------------------------------------------------------------------
static double gib(uint64_t b) { return (double)b / (1024.0 * 1024.0 * 1024.0); }

// MemAvailable from /proc/meminfo (kB -> bytes). 0 if unreadable.
static uint64_t host_mem_available_bytes() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char key[64];
    unsigned long long val_kb = 0;
    uint64_t out = 0;
    while (fscanf(f, "%63s %llu kB\n", key, &val_kb) == 2) {
        if (0 == strncmp(key, "MemAvailable:", 13)) { out = (uint64_t)val_kb * 1024ULL; break; }
    }
    fclose(f);
    return out;
}

int test_recurse_scale() {
    // ---- size the run from the node's actual host RAM (never exceed it) ----
    const uint64_t mem_avail = host_mem_available_bytes();
    printf("[scale500] host MemAvailable: %.1f GiB\n", gib(mem_avail));
    if (mem_avail < (64ULL << 30)) {
        printf("[scale500] too little host RAM to demonstrate scale-out; skipping\n");
        return TEST_SKIP;
    }

    // Gallatin is segregated-fit: the ~2.2 KiB recurse task rounds UP to the
    // 4096 B size class, so that's the real per-task heap cost (plus a ~256 B
    // FlowTask continuation per node, covered by the 1.8x pool margin below).
    const uint64_t task_size = 4096ULL;
    const uint64_t margin    = 96ULL << 30;                     // OS/driver/ring/dirs headroom
    const uint64_t TARGET    = 600ULL << 30;                    // upper bound on peak we aim for
    // Peak live ~= 1.5x the leaf frontier. Aim peak at min(TARGET, ~62% of RAM).
    uint64_t peak_budget = (mem_avail * 62ULL) / 100ULL;
    if (peak_budget > TARGET) peak_budget = TARGET;

    // ---- backing mode ----
    //   default            : single managed (UVM) pool (SCALE500 env absent)
    //   SCALE500_DEVICE=1   : single device_only pool (A/B control)
    //   SCALE500_TWOTIER=1  : explicit device_only pool (< VRAM) + pinned-host
    //                         overflow; SCALE500_DEVICE_GIB / SCALE500_HOST_GIB
    //                         size the two tiers (default 48 / 200 GiB).
    const char* env_d = getenv("SCALE500_DEPTH");
    const uint32_t forced_D = env_d ? (uint32_t)atoi(env_d) : 0;
    const char* env_dev = getenv("SCALE500_DEVICE");
    const bool use_device = (env_dev && atoi(env_dev) != 0);
    const char* env_tt = getenv("SCALE500_TWOTIER");
    const bool use_twotier = (env_tt && atoi(env_tt) != 0);
    const uint64_t tt_dev_bytes  = (uint64_t)(getenv("SCALE500_DEVICE_GIB") ? atoi(getenv("SCALE500_DEVICE_GIB")) : 48) << 30;
    const uint64_t tt_host_bytes = (uint64_t)(getenv("SCALE500_HOST_GIB")   ? atoi(getenv("SCALE500_HOST_GIB"))   : 200) << 30;

    // Depth. Forced by SCALE500_DEPTH for the sweeps; else derived from budget.
    uint32_t D;
    if (forced_D > 0) {
        D = forced_D;
    } else {
        uint64_t budget = use_twotier ? (uint64_t)((double)(tt_dev_bytes + tt_host_bytes) * 0.55) : peak_budget;
        double leaves_target = (double)budget / (1.5 * (double)task_size);
        D = (leaves_target > 1.0) ? (uint32_t)std::floor(std::log2(leaves_target)) : 1;
        if (D > 34) D = 34;
    }

    const uint64_t leaves     = (1ULL << D);
    const uint64_t est_peak   = (uint64_t)((double)leaves * (double)task_size * 1.5);   // ~1.5x leaves live
    // Single-pool (managed/device) heap sizing: ~3x leaf frontier (4096 B recurse
    // task + 256 B FlowTask + Gallatin fragmentation headroom), floored at ~16 GiB.
    uint64_t pool_bytes = (uint64_t)((double)leaves * (double)task_size * 3.0);
    if (pool_bytes < (16ULL << 30)) pool_bytes = (16ULL << 30);
    // Executor pointer ring (task pointers, 8 B): stays device-resident. ~3/leaf.
    uint64_t ring_bytes = leaves * 24ULL;
    if (ring_bytes < (1ULL << 30)) ring_bytes = (1ULL << 30);
    const uint64_t ring_slots = ring_bytes / (uint64_t)sizeof(TestExecutor::TaskType);

    // Host-RAM feasibility guard.
    const uint64_t host_need = use_twotier ? (tt_host_bytes + (8ULL << 30))
                                           : (pool_bytes + ring_bytes + margin);
    if (host_need > mem_avail) {
        printf("[scale500] depth %u needs %.1f GiB host > avail %.1f GiB; skipping\n",
               D, gib(host_need), gib(mem_avail));
        return TEST_SKIP;
    }

    const uint64_t total_nodes  = (1ULL << (D + 1)) - 1ULL;   // full binary tree
    const uint64_t expected_sum = total_nodes;                // each node contributes 1
    printf("[scale500] task_size~%llu B, depth D=%u, leaves=%llu, total_nodes=%llu, EST PEAK LIVE=%.1f GiB\n",
           (unsigned long long)task_size, D, (unsigned long long)leaves,
           (unsigned long long)total_nodes, gib(est_peak));

    // ---- boot the allocator ----
    if (use_twotier) {
        printf("[scale500] allocator backing: TWO-TIER (device %.0f GiB + pinned-host %.0f GiB)\n",
               gib(tt_dev_bytes), gib(tt_host_bytes));
        andes_test_init_global_allocator_combined(tt_dev_bytes, tt_host_bytes, 42);
    } else if (use_device) {
        printf("[scale500] allocator backing: device_only (pool %.1f GiB)\n", gib(pool_bytes));
        andes_test_init_global_allocator(pool_bytes, 42);
    } else {
        printf("[scale500] allocator backing: managed (pool %.1f GiB)\n", gib(pool_bytes));
        andes_test_init_global_allocator_managed(pool_bytes, 42);
    }

    // The ~2 KiB recurse arg is passed by value through the device functor, so
    // it lands on the per-thread device stack (default ~1 KiB). Bump it.
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    size_t dfree0 = 0, dtot = 0;
    cudaMemGetInfo(&dfree0, &dtot);
    printf("[scale500] device free after boot: %.1f GiB / %.1f GiB; host avail now %.1f GiB\n",
           gib(dfree0), gib(dtot), gib(host_mem_available_bytes()));

    // Two-tier: probe the host_only overflow pool in isolation before the run,
    // to localize any spill-path fault (alloc / plain access / device atomic).
    if (use_twotier) {
        int* h_stage = nullptr; unsigned int* h_val = nullptr;
        cudaHostAlloc((void**)&h_stage, sizeof(int), cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_val, sizeof(unsigned int), cudaHostAllocMapped);
        *h_stage = -99; *h_val = 0;
        int* d_stage = nullptr; unsigned int* d_val = nullptr;
        cudaHostGetDevicePointer((void**)&d_stage, h_stage, 0);
        cudaHostGetDevicePointer((void**)&d_val, h_val, 0);
        host_overflow_probe_kernel<<<1, 1>>>(d_stage, d_val);
        cudaError_t pe = cudaDeviceSynchronize();
        printf("[scale500] HOST-POOL PROBE: stage=%d val=0x%X sync=%s "
               "(1=alloc 2=write 3=readback 4=atomic 5=owns-checked 6=routed-free-ok; "
               "val 0xDEAD=device MISROUTES host ptr, 0x600D=routes ok; -1=null -2=mismatch)\n",
               *h_stage, *h_val, cudaGetErrorString(pe));
        if (pe != cudaSuccess) {
            printf("[scale500] host_only overflow path faulted at stage %d — unusable here; aborting.\n", *h_stage);
            cudaFreeHost(h_stage); cudaFreeHost(h_val);
            return TEST_FAILURE;
        }
        cudaFreeHost(h_stage); cudaFreeHost(h_val);
    }

    // Parallel host-exhaust diagnostic (SCALE500_HOSTX): millions of CONCURRENT
    // host allocations, as the recursion does when it spills.
    if (use_twotier && getenv("SCALE500_HOSTX")) {
        unsigned long long* h_cnt = nullptr; int* h_done = nullptr;
        cudaHostAlloc((void**)&h_cnt, sizeof(unsigned long long), cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_done, sizeof(int), cudaHostAllocMapped);
        *h_cnt = 0; *h_done = -99;
        unsigned long long* d_cnt = nullptr; int* d_done = nullptr;
        cudaHostGetDevicePointer((void**)&d_cnt, h_cnt, 0);
        cudaHostGetDevicePointer((void**)&d_done, h_done, 0);
        host_parallel_alloc_kernel<<<4096, 256>>>(d_cnt, d_done);   // ~1M threads x 32
        cudaError_t he = cudaDeviceSynchronize();
        printf("[scale500] PARALLEL HOST-EXHAUST: done=%d count=%llu sync=%s "
               "(fault => host_only pool concurrency/scale bug — the spill crash)\n",
               *h_done, (unsigned long long)*h_cnt, cudaGetErrorString(he));
        cudaFreeHost(h_cnt); cudaFreeHost(h_done);
        return TEST_SKIP;
    }

    // CDP diagnostic (SCALE500_CDPPROBE): can a CDP child kernel (how the
    // executor processes tasks) access a HOST-mapped allocation like a spilled
    // task? host-flag != 22 or a fault => that's the recursion crash.
    if (use_twotier && getenv("SCALE500_CDPPROBE")) {
        int *h_d = nullptr, *h_h = nullptr;
        cudaHostAlloc((void**)&h_d, sizeof(int), cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_h, sizeof(int), cudaHostAllocMapped);
        *h_d = -99; *h_h = -99;
        int *d_d = nullptr, *d_h = nullptr;
        cudaHostGetDevicePointer((void**)&d_d, h_d, 0);
        cudaHostGetDevicePointer((void**)&d_h, h_h, 0);
        cdp_probe_kernel<<<1, 1>>>(d_d, d_h);
        cudaError_t ce = cudaDeviceSynchronize();
        printf("[scale500] CDP PROBE: device-task-flag=%d (expect 12) host-task-flag=%d (expect 22) sync=%s\n",
               *h_d, *h_h, cudaGetErrorString(ce));
        cudaFreeHost(h_d); cudaFreeHost(h_h);
        return TEST_SKIP;
    }

    // Device-exhaust diagnostic (SCALE500_DEVPROBE): run instead of the
    // recursion to see whether the device_only pool returns null cleanly on
    // fill or crashes (suspected sm_120 fault).
    if (use_twotier && getenv("SCALE500_DEVPROBE")) {
        int* h_done = nullptr; unsigned long long* h_cnt = nullptr;
        cudaHostAlloc((void**)&h_done, sizeof(int), cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_cnt, sizeof(unsigned long long), cudaHostAllocMapped);
        *h_done = -99; *h_cnt = 0;
        int* d_done = nullptr; unsigned long long* d_cnt = nullptr;
        cudaHostGetDevicePointer((void**)&d_done, h_done, 0);
        cudaHostGetDevicePointer((void**)&d_cnt, h_cnt, 0);
        device_exhaust_probe_kernel<<<1, 1>>>(d_done, d_cnt);
        cudaError_t de = cudaDeviceSynchronize();
        printf("[scale500] DEVICE-EXHAUST PROBE: done=%d count=%llu sync=%s "
               "(done=1 => clean null after count allocs; fault => device pool CRASHED on fill)\n",
               *h_done, (unsigned long long)*h_cnt, cudaGetErrorString(de));
        cudaFreeHost(h_done); cudaFreeHost(h_cnt);
        return TEST_SKIP;
    }

    // Parallel device-exhaust diagnostic (SCALE500_DEVX): fill the device_only
    // pool from a big concurrent grid (as the recursion does at saturation) to
    // test whether the sm_120 device pool crashes on concurrent near-full alloc
    // — the leading two-tier spill-crash hypothesis. A fault here is the smoking
    // gun (single-thread DEVPROBE reaches null cleanly; this may not).
    if (use_twotier && getenv("SCALE500_DEVX")) {
        unsigned long long* h_cnt = nullptr; int* h_done = nullptr;
        cudaHostAlloc((void**)&h_cnt, sizeof(unsigned long long), cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_done, sizeof(int), cudaHostAllocMapped);
        *h_cnt = 0; *h_done = -99;
        unsigned long long* d_cnt = nullptr; int* d_done = nullptr;
        cudaHostGetDevicePointer((void**)&d_cnt, h_cnt, 0);
        cudaHostGetDevicePointer((void**)&d_done, h_done, 0);
        device_parallel_alloc_kernel<<<8192, 256>>>(d_cnt, d_done);   // ~2M threads x 64
        cudaError_t xe = cudaDeviceSynchronize();
        printf("[scale500] PARALLEL DEVICE-EXHAUST: done=%d count=%llu sync=%s "
               "(fault => device_only pool crashes on CONCURRENT near-full fill — the spill crash)\n",
               *h_done, (unsigned long long)*h_cnt, cudaGetErrorString(xe));
        cudaFreeHost(h_cnt); cudaFreeHost(h_done);
        return TEST_SKIP;
    }

    // Two-tier / device: device-resident executor buffers (the pointer ring +
    // directories fit VRAM easily). Managed: scale_out (managed buffers).
    TestExecutor* executor = (use_twotier || use_device)
        ? TestExecutor::builder().max_threads_per_task(1u << 16).pool_capacity(ring_slots).build()
        : TestExecutor::builder().max_threads_per_task(1u << 16).scale_out(ring_bytes).build();
    if (!executor) { printf("[scale500] executor build failed\n"); return TEST_FAILURE; }

    auto pipeline = flow(executor)
        .recurse(ForkRecurse{})
        .transform(ReturnOneU64{})
        .reduce(SumU64Recurse{});

    ForkArg root{};
    root.depth = D;

    printf("[scale500] launching recursion to depth %u ...\n", D);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    auto handle = pipeline.finalize_with_result().submit(root);
    executor->launch_tasks();
    cudaError_t err = cudaDeviceSynchronize();

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    size_t dfree1 = 0;
    cudaMemGetInfo(&dfree1, &dtot);
    printf("[scale500] post-run device free: %.1f GiB; host avail now %.1f GiB; elapsed %.1f s; sync=%s\n",
           gib(dfree1), gib(host_mem_available_bytes()), secs, cudaGetErrorString(err));

    uint64_t result = handle.get();
    printf("[scale500] reduce result=%llu expected=%llu (%s)\n",
           (unsigned long long)result, (unsigned long long)expected_sum,
           result == expected_sum ? "MATCH" : "MISMATCH");

    TestExecutor::free_on_device(executor);

    if (err != cudaSuccess) return TEST_FAILURE;
    return (result == expected_sum) ? TEST_SUCCESS : TEST_FAILURE;
}
