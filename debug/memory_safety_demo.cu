/**
 * @file memory_safety_demo.cu
 * @brief Runnable demo of every Andes memory-safety detection path.
 *
 * Build with both safety modes on:
 *
 *   cmake .. -DANDES_POISON=ON -DANDES_TRACK_ALLOCS=ON \
 *            -DCMAKE_BUILD_TYPE=Debug -DLINFO=ON
 *   cmake --build . --target memory_safety_demo
 *
 * Then pick a scenario from the command line. Each scenario is a
 * deliberate bug; they exit non-zero and (where applicable) print the
 * trap message that the safety system produced. Run them one at a time —
 * a trap kills the CUDA context, so subsequent kernels in the same
 * process would fail.
 *
 *   ./memory_safety_demo safe          # clean run, leak report at exit
 *   ./memory_safety_demo oob           # trap: trailing red zone corrupted
 *   ./memory_safety_demo uaf           # show use-after-free 0xDF fill
 *   ./memory_safety_demo double-free   # trap: double-free with both sites
 *   ./memory_safety_demo unknown-free  # trap: free of untracked pointer
 *   ./memory_safety_demo leak          # leak report shows the unfreed alloc
 *   ./memory_safety_demo snapshot      # snapshot/diff bracketing
 *   ./memory_safety_demo all-clean     # exercise everything that doesn't trap
 *
 * For interactive debugging, run under cuda-gdb:
 *
 *   cuda-gdb --args ./memory_safety_demo oob
 *   (cuda-gdb) catch signal SIGTRAP
 *   (cuda-gdb) run
 *   # trap fires; `bt` walks back to scenario_oob's deliberate write.
 */

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/alloc_tracker.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace ms = andes;

// =========================================================================
// Scenario 1: clean run.
//
// Allocates and frees the same set of pointers. Should emit:
//   [andes/track] STATS: peak live = 4 allocations, ...
//   [andes/track] no leaks: every allocation was freed.
// =========================================================================
__global__ void scenario_safe_kernel() {
    if (threadIdx.x != 0) return;
    void* a = ms::global_malloc(64);
    void* b = ms::global_malloc(128);
    // Touch every byte (poison validation runs at free time).
    char* ca = (char*)a; for (int i = 0; i < 64; ++i)  ca[i] = (char)i;
    char* cb = (char*)b; for (int i = 0; i < 128; ++i) cb[i] = (char)i;
    ms::global_free(a);
    ms::global_free(b);
}

// =========================================================================
// Scenario 2: out-of-bounds write.
//
// Allocates 40 bytes, writes 48. The write past the user region clobbers
// the trailing red zone. global_free's poison check prints:
//
//   [andes/poison] FATAL: trailing red zone corrupted at user=0x... (size=40)
//
// followed by `asm volatile("trap;")`. Under cuda-gdb the trap frame is
// at andes/utils/global_allocator.cuh; `up` walks back here.
// =========================================================================
__global__ void scenario_oob_kernel() {
    if (threadIdx.x != 0) return;
    void* p = ms::global_malloc(40);
    char* cp = (char*)p;
    for (int i = 0; i < 48; ++i) cp[i] = 0xAA;   // <-- 8 bytes past end
    ms::global_free(p);  // poison check fires here
}

// =========================================================================
// Scenario 3: use-after-free.
//
// Frees an allocation, then reads from it. Under ANDES_POISON, the free
// path overwrites the body with 0xDF, so the stale read returns garbage
// instead of plausible-looking data. We capture a few bytes and print
// them — the user should see 0xDF.
//
// Note: this scenario does NOT trap; it just demonstrates that the freed
// region holds the poison pattern. ASan-style "any access after free
// faults" is not possible here because Gallatin's pool keeps the bytes
// mapped.
// =========================================================================
__global__ void scenario_uaf_kernel(unsigned char* mirror_out, int n) {
    if (threadIdx.x != 0) return;
    void* p = ms::global_malloc(64);
    unsigned char* cp = (unsigned char*)p;
    for (int i = 0; i < 64; ++i) cp[i] = 0xAA;
    ms::global_free(p);
    // Stale read: poison-fill should have overwritten with 0xDF.
    for (int i = 0; i < n; ++i) mirror_out[i] = cp[i];
}

// =========================================================================
// Scenario 4: double-free.
//
// Calls global_free twice on the same pointer. The tracker's CAS on the
// slot fails on the second call, producing:
//
//   [andes/track] FATAL: free of <ptr> -- full table scan found no match
//      free site:  /.../memory_safety_demo.cu:NNN
//
// Or, if the second free races within the same warp, the alloc-site is
// also reported.
// =========================================================================
__global__ void scenario_double_free_kernel() {
    if (threadIdx.x != 0) return;
    void* p = ms::global_malloc(32);
    ms::global_free(p);
    ms::global_free(p);   // <-- second free traps
}

// =========================================================================
// Scenario 5: free of an untracked pointer.
//
// Pass a wild pointer to global_free. The tracker scans for it, finds
// nothing, and traps with the offending free site.
// =========================================================================
__global__ void scenario_unknown_free_kernel() {
    if (threadIdx.x != 0) return;
    // A real allocation we DO want, just to make sure the tracker is alive
    void* p = ms::global_malloc(16);
    // Fabricate a pointer that wasn't tracked.
    void* fake = (void*)((uintptr_t)p + 0x1000);
    ms::global_free(fake);   // <-- traps
}

// =========================================================================
// Scenario 6: classic leak.
//
// Allocate a few objects, free some, leave one behind. The leak report
// at shutdown shows exactly which file:line allocated the survivor.
// =========================================================================
__global__ void scenario_leak_kernel() {
    if (threadIdx.x != 0) return;
    void* a = ms::global_malloc(48);   // freed
    void* b = ms::global_malloc(72);   // LEAKED
    void* c = ms::global_malloc(16);   // freed
    ms::global_free(a);
    ms::global_free(c);
    (void)b;  // intentionally unfree'd
}

// =========================================================================
// Scenario 7: snapshot / diff.
//
// "Phase 1" allocates and frees three buffers (no leak). Then we take a
// snapshot, "phase 2" leaks two buffers, and diff_against the snapshot
// reports exactly two new allocations.
// =========================================================================
__global__ void scenario_phase1_kernel() {
    if (threadIdx.x != 0) return;
    void* a = ms::global_malloc(8);
    void* b = ms::global_malloc(16);
    void* c = ms::global_malloc(32);
    ms::global_free(a);
    ms::global_free(b);
    ms::global_free(c);
}

__global__ void scenario_phase2_kernel() {
    if (threadIdx.x != 0) return;
    void* leaked1 = ms::global_malloc(96);   // LEAKED
    void* leaked2 = ms::global_malloc(112);  // LEAKED
    (void)leaked1; (void)leaked2;
}

// =========================================================================
// Driver.
// =========================================================================
static void usage(const char* argv0) {
    fprintf(stderr,
        "Usage: %s <scenario>\n"
        "Scenarios:\n"
        "  safe           clean alloc/free, leak report shows 0\n"
        "  oob            out-of-bounds write trips poison check\n"
        "  uaf            print bytes from a freed allocation (expect 0xDF)\n"
        "  double-free    second free traps with alloc+free sites\n"
        "  unknown-free   free of a wild pointer traps\n"
        "  leak           one allocation survives; tracker reports it\n"
        "  snapshot       snapshot/diff bracketing across two phases\n"
        "  all-clean      run everything that doesn't trap\n",
        argv0);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    const char* sc = argv[1];

    // 256 MiB pool is plenty for the demo and keeps the tracker's managed
    // RAM small (~512 MiB by default).
    ms::init_global_allocator(256ULL * 1024 * 1024, 42);

    auto sync_check = [](const char* name) {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "[demo] %s: cuda error: %s\n",
                    name, cudaGetErrorString(err));
            return 1;
        }
        return 0;
    };

    int rc = 0;

    if (!strcmp(sc, "safe") || !strcmp(sc, "all-clean")) {
        fprintf(stderr, "\n=== safe ===\n");
        scenario_safe_kernel<<<1, 1>>>();
        rc = sync_check("safe");
    }
    if (rc == 0 && !strcmp(sc, "oob")) {
        fprintf(stderr, "\n=== oob (expect a poison trap) ===\n");
        scenario_oob_kernel<<<1, 1>>>();
        rc = sync_check("oob");
    }
    if (rc == 0 && (!strcmp(sc, "uaf") || !strcmp(sc, "all-clean"))) {
        fprintf(stderr, "\n=== uaf (expect 0xDF in the freed region) ===\n");
        constexpr int N = 16;
        unsigned char* mirror = nullptr;
        cudaMallocManaged(&mirror, N);
        memset(mirror, 0, N);
        scenario_uaf_kernel<<<1, 1>>>(mirror, N);
        rc = sync_check("uaf");
        fprintf(stderr, "[demo] freed-region read-back: ");
        for (int i = 0; i < N; ++i) fprintf(stderr, "%02x ", mirror[i]);
        fprintf(stderr, "\n");
        cudaFree(mirror);
    }
    if (rc == 0 && !strcmp(sc, "double-free")) {
        fprintf(stderr, "\n=== double-free (expect a tracker trap) ===\n");
        scenario_double_free_kernel<<<1, 1>>>();
        rc = sync_check("double-free");
    }
    if (rc == 0 && !strcmp(sc, "unknown-free")) {
        fprintf(stderr, "\n=== unknown-free (expect a tracker trap) ===\n");
        scenario_unknown_free_kernel<<<1, 1>>>();
        rc = sync_check("unknown-free");
    }
    if (rc == 0 && (!strcmp(sc, "leak") || !strcmp(sc, "all-clean"))) {
        fprintf(stderr, "\n=== leak (one allocation will survive) ===\n");
        scenario_leak_kernel<<<1, 1>>>();
        rc = sync_check("leak");
    }
    if (rc == 0 && (!strcmp(sc, "snapshot") || !strcmp(sc, "all-clean"))) {
        fprintf(stderr, "\n=== snapshot/diff ===\n");
        scenario_phase1_kernel<<<1, 1>>>();
        rc = sync_check("phase1");
        if (rc) goto teardown;

        // Snapshot AFTER phase 1 (which had no leak), BEFORE phase 2.
        auto snap = ms::take_snapshot();
        fprintf(stderr, "[demo] snapshot taken at seq=%llu\n",
                (unsigned long long)snap.seq);

        scenario_phase2_kernel<<<1, 1>>>();
        rc = sync_check("phase2");
        if (rc) goto teardown;

        unsigned long long new_leaks = ms::diff_against(snap, /*max_print=*/4);
        fprintf(stderr, "[demo] diff_against returned %llu (expected 2)\n",
                new_leaks);
    }

teardown:
    // free_global_allocator drains the framework registry, runs the leak
    // report, and tears down the tracker. If we trapped earlier the CUDA
    // context is dead and this becomes a best-effort no-op.
    ms::free_global_allocator();
    return rc;
}
