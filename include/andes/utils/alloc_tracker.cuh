// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file alloc_tracker.cuh
 * @brief Valgrind-style allocation tracker for the andes global allocator.
 *
 * When ANDES_TRACK_ALLOCS is defined, every call to global_malloc / global_free
 * inserts/erases a record in a managed-memory open-addressing hash table.
 *
 * Three reports are produced at shutdown by report_leaks():
 *
 *   1. **Stats**: peak live-count and peak live-bytes during execution
 *      (host-readable atomics maintained by track_alloc/track_free).
 *
 *   2. **Per-site summary**: a device-side site hashmap groups every leaked
 *      allocation by its (__FILE__, __LINE__) origin and prints one line per
 *      site with `count` and `bytes` totals. This is the headline output —
 *      ten thousand identical leaks collapse to a single readable line.
 *
 *   3. **Sample detail (optional)**: up to `max_print` raw `(ptr, size, site)`
 *      lines for hand-debugging a specific pointer in cuda-gdb.
 *
 * Free traps (double-free / unknown-free) print both the offending free site
 * AND the original alloc site (read out of the slot), so a misbehaving free
 * gives you both endpoints of the bug at once.
 *
 * If a host-side caller forgets to invoke free_global_allocator(), an
 * std::atexit hook runs report_leaks() on the way out as a safety net.
 *
 * Storage:
 *   - Slot table: cudaMallocManaged AllocSlot[capacity] (32 B each).
 *     capacity = (pool_bytes / ANDES_TRACK_MIN_ALLOC) * ANDES_TRACK_LOAD_FACTOR.
 *   - Site table: cudaMallocManaged LeakSiteSlot[ANDES_TRACK_SITES] (40 B each).
 *     A few thousand slots is plenty — sites are static call locations.
 *
 * This file is debug-only. It assumes the andes wrapper is the *only* path
 * through which Gallatin allocations are produced; if a TU calls Gallatin
 * directly the tracker will report spurious leaks or trap on free.
 */

#ifndef ANDES_ALLOC_TRACKER_CUH
#define ANDES_ALLOC_TRACKER_CUH

#ifdef ANDES_TRACK_ALLOCS

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <gpu_error/gpu_singleton.cuh>
#include <andes/utils/device_trap.cuh>

#ifndef ANDES_TRACK_MIN_ALLOC
#define ANDES_TRACK_MIN_ALLOC 32
#endif

#ifndef ANDES_TRACK_LOAD_FACTOR
#define ANDES_TRACK_LOAD_FACTOR 2
#endif

#ifndef ANDES_TRACK_SITES
#define ANDES_TRACK_SITES 4096
#endif

namespace andes {

struct AllocSlot {
    unsigned long long key;     //  8 B  ptr (or EMPTY/TOMBSTONE)
    unsigned long long size;    //  8 B  user_size requested
    const char* file;           //  8 B  device-addressable __FILE__ literal
    int line;                   //  4 B  __LINE__
    int _pad;                   //  4 B
    unsigned long long seq;     //  8 B  monotonic alloc sequence (snapshot/diff)
};

struct LeakSiteSlot {
    unsigned long long key;     //  8 B  encoded (file ^ line<<13); 0 = empty
    const char* file;           //  8 B  for printf
    int line;                   //  4 B
    int _pad;                   //  4 B
    unsigned long long count;   //  8 B
    unsigned long long bytes;   //  8 B
};

static constexpr unsigned long long ANDES_TRACK_EMPTY     = 0ULL;
static constexpr unsigned long long ANDES_TRACK_TOMBSTONE = ~0ULL;

struct AllocTracker {
    AllocSlot* slots;
    unsigned long long capacity;     // power of two
    unsigned long long mask;

    LeakSiteSlot* sites;             // capacity = ANDES_TRACK_SITES (pow2)
    unsigned long long site_mask;

    // Live + peak stats. Host-readable from managed memory after sync.
    unsigned long long live_count;
    unsigned long long live_bytes;
    unsigned long long peak_count;
    unsigned long long peak_bytes;

    // Monotonic allocation sequence — assigned to every slot at insert and
    // captured by take_snapshot(). diff_against(snap) reports any live slot
    // whose seq > snap.seq, i.e. any allocation made after the snapshot.
    unsigned long long alloc_seq;
};

using alloc_tracker_singleton = gpu_error::gpu_singleton<AllocTracker>;

__host__ __device__ inline unsigned long long andes_track_hash(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return x;
}

__host__ inline unsigned long long andes_track_round_up_pow2(unsigned long long x) {
    if (x <= 1) return 1;
    unsigned long long p = 1;
    while (p < x) p <<= 1;
    return p;
}

__host__ inline unsigned long long report_leaks(unsigned int max_print = 16);
__host__ inline void destroy_alloc_tracker();
// Forward-declared from global_allocator.cuh so atexit can drain framework
// allocations (TaskPath etc.) before reporting leaks. Otherwise the last
// flow's TaskPath shows up because no subsequent copy_to_device fires.
__host__ inline void drain_framework_registry();

namespace _track_detail {
// Host-side flag — checked by the atexit handler so we don't round-trip to
// the GPU just to find out whether the tracker is live (the GPU context
// may already be gone by the time atexit fires).
inline bool& tracker_live_flag() { static bool live = false; return live; }

__host__ inline void atexit_handler() {
    if (!tracker_live_flag()) return;
    fprintf(stderr,
            "[andes/track] atexit: free_global_allocator() was not called; "
            "running leak report on the way out.\n");
    // Best-effort. If the CUDA context is already gone the kernel launches
    // inside drain/report will return errors; the managed memory will
    // simply be released by the OS on exit.
    drain_framework_registry();  // free TaskPath etc. so they don't show up
    report_leaks(8);
    destroy_alloc_tracker();
}
}  // namespace _track_detail

__host__ inline void init_alloc_tracker(unsigned long long pool_bytes) {
    AllocTracker existing = alloc_tracker_singleton::read_instance();
    if (existing.slots != nullptr) {
        fprintf(stderr,
                "[andes/track] tracker already initialized (%llu slots); "
                "additional pool of %llu bytes will share it\n",
                existing.capacity, pool_bytes);
        return;
    }

    unsigned long long min_alloc = ANDES_TRACK_MIN_ALLOC;
    unsigned long long load = ANDES_TRACK_LOAD_FACTOR;
    unsigned long long est_max = (pool_bytes / min_alloc) * load;
    unsigned long long cap = andes_track_round_up_pow2(est_max);
    if (cap < 1024) cap = 1024;

    unsigned long long site_cap = andes_track_round_up_pow2(ANDES_TRACK_SITES);
    if (site_cap < 64) site_cap = 64;

    AllocTracker t{};
    t.capacity = cap;
    t.mask = cap - 1;
    t.site_mask = site_cap - 1;
    t.live_count = 0;
    t.live_bytes = 0;
    t.peak_count = 0;
    t.peak_bytes = 0;
    t.alloc_seq = 0;

    size_t bytes = (size_t)cap * sizeof(AllocSlot);
    cudaError_t err = cudaMallocManaged((void**)&t.slots, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr,
                "[andes/track] FATAL: failed to cudaMallocManaged %llu bytes (%llu slots): %s\n",
                (unsigned long long)bytes, cap, cudaGetErrorString(err));
        std::abort();
    }
    cudaMemset(t.slots, 0, bytes);

    size_t site_bytes = (size_t)site_cap * sizeof(LeakSiteSlot);
    err = cudaMallocManaged((void**)&t.sites, site_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr,
                "[andes/track] FATAL: failed to cudaMallocManaged %llu bytes for site table: %s\n",
                (unsigned long long)site_bytes, cudaGetErrorString(err));
        std::abort();
    }
    cudaMemset(t.sites, 0, site_bytes);
    cudaDeviceSynchronize();

    fprintf(stderr,
            "[andes/track] allocation tracker: %llu slots, %.2f GiB managed memory "
            "(+ %llu site slots, %llu KiB)\n",
            cap, (double)bytes / (1024.0 * 1024.0 * 1024.0),
            site_cap, (unsigned long long)(site_bytes / 1024));

    alloc_tracker_singleton::write_instance(t);
    _track_detail::tracker_live_flag() = true;

    static bool atexit_registered = false;
    if (!atexit_registered) {
        std::atexit(_track_detail::atexit_handler);
        atexit_registered = true;
    }
}

// =========================================================================
// track_alloc / track_free — called from within global_malloc / global_free
// under ANDES_TRACK_ALLOCS.
// =========================================================================

__device__ inline void track_alloc(void* ptr, unsigned long long size,
                                   const char* file, int line) {
    if (ptr == nullptr) return;
    AllocTracker& t = alloc_tracker_singleton::instance();
    unsigned long long key = (unsigned long long)ptr;
    unsigned long long h = andes_track_hash(key) & t.mask;

    for (unsigned long long step = 0; step < t.capacity; ++step) {
        unsigned long long idx = (h + step) & t.mask;
        unsigned long long prev = atomicCAS(&t.slots[idx].key,
                                            ANDES_TRACK_EMPTY, key);
        if (prev == ANDES_TRACK_EMPTY ||
            (prev == ANDES_TRACK_TOMBSTONE &&
             atomicCAS(&t.slots[idx].key, ANDES_TRACK_TOMBSTONE, key) == ANDES_TRACK_TOMBSTONE)) {
            t.slots[idx].size = size;
            t.slots[idx].file = file;
            t.slots[idx].line = line;
            // Stamp a unique allocation sequence so snapshot/diff can tell
            // apart "this slot existed at snapshot time" from "this slot
            // is a new allocation that happened to land at the same key."
            t.slots[idx].seq = atomicAdd(&t.alloc_seq, 1ULL) + 1ULL;
            // Bump live + peak.
            unsigned long long lc = atomicAdd(&t.live_count, 1ULL) + 1ULL;
            unsigned long long lb = atomicAdd(&t.live_bytes, size) + size;
            atomicMax(&t.peak_count, lc);
            atomicMax(&t.peak_bytes, lb);
            return;
        }
    }
    printf("[andes/track] FATAL: tracker full while inserting %p (size %llu, "
           "site %s:%d). Bump ANDES_TRACK_LOAD_FACTOR or shrink the pool.\n",
           ptr, size, file ? file : "?", line);
    andes::device_trap();
}

__device__ inline void track_free(void* ptr, const char* free_file, int free_line) {
    if (ptr == nullptr) return;
    AllocTracker& t = alloc_tracker_singleton::instance();
    unsigned long long key = (unsigned long long)ptr;
    unsigned long long h = andes_track_hash(key) & t.mask;

    for (unsigned long long step = 0; step < t.capacity; ++step) {
        unsigned long long idx = (h + step) & t.mask;
        unsigned long long cur = t.slots[idx].key;
        if (cur == ANDES_TRACK_EMPTY) {
            printf("[andes/track] FATAL: free of untracked pointer %p\n"
                   "   free site:    %s:%d\n",
                   ptr, free_file ? free_file : "?", free_line);
            andes::device_trap();
        }
        if (cur == key) {
            unsigned long long size  = t.slots[idx].size;
            const char* alloc_file   = t.slots[idx].file;
            int         alloc_line   = t.slots[idx].line;
            unsigned long long prev  = atomicCAS(&t.slots[idx].key,
                                                 key, ANDES_TRACK_TOMBSTONE);
            if (prev == key) {
                // No 64-bit atomicSub on CUDA; add the wrapping two's complement.
                atomicAdd(&t.live_count, (unsigned long long)-1LL);
                atomicAdd(&t.live_bytes, (unsigned long long)0ULL - size);
                return;
            }
            // Lost race; another thread freed first. Fall through and keep
            // probing — but this is itself a double-free signal.
            printf("[andes/track] FATAL: double-free of %p (size %llu)\n"
                   "   alloc site:   %s:%d\n"
                   "   free site:    %s:%d\n",
                   ptr, size,
                   alloc_file ? alloc_file : "?", alloc_line,
                   free_file  ? free_file  : "?", free_line);
            andes::device_trap();
        }
    }
    printf("[andes/track] FATAL: free of %p — full table scan found no match\n"
           "   free site:    %s:%d\n",
           ptr, free_file ? free_file : "?", free_line);
    andes::device_trap();
}

// =========================================================================
// Device-side report: aggregator + per-site printer.
// =========================================================================
namespace {

__device__ inline void site_insert(LeakSiteSlot* sites, unsigned long long site_mask,
                                   const char* file, int line,
                                   unsigned long long size) {
    unsigned long long site_key = ((unsigned long long)(uintptr_t)file)
                                ^ (((unsigned long long)(uint32_t)line) << 13);
    if (site_key == 0) site_key = 1;  // 0 reserved for empty
    unsigned long long h = andes_track_hash(site_key) & site_mask;
    for (unsigned long long step = 0; step <= site_mask; ++step) {
        unsigned long long idx = (h + step) & site_mask;
        unsigned long long prev = atomicCAS(&sites[idx].key, 0ULL, site_key);
        if (prev == 0ULL) {
            sites[idx].file = file;
            sites[idx].line = line;
            atomicAdd(&sites[idx].count, 1ULL);
            atomicAdd(&sites[idx].bytes, size);
            return;
        }
        if (prev == site_key) {
            atomicAdd(&sites[idx].count, 1ULL);
            atomicAdd(&sites[idx].bytes, size);
            return;
        }
        // Different site, probe next.
    }
    // Site table full — drop silently (fallback: site appears in the raw
    // detail dump below).
}

__global__ void andes_track_aggregate_kernel(unsigned long long* out_count,
                                             unsigned long long* out_bytes,
                                             unsigned int* out_printed,
                                             unsigned int max_print) {
    AllocTracker& t = alloc_tracker_singleton::instance();
    unsigned long long tid    = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = tid; i < t.capacity; i += stride) {
        unsigned long long k = t.slots[i].key;
        if (k == ANDES_TRACK_EMPTY || k == ANDES_TRACK_TOMBSTONE) continue;
        unsigned long long sz   = t.slots[i].size;
        const char*        file = t.slots[i].file;
        int                line = t.slots[i].line;
        atomicAdd(out_count, 1ULL);
        atomicAdd(out_bytes, sz);
        site_insert(t.sites, t.site_mask, file, line, sz);
        unsigned int idx = atomicAdd(out_printed, 1u);
        if (idx < max_print) {
            printf("[andes/track]   leak: ptr=0x%llx size=%llu at %s:%d\n",
                   k, sz, file ? file : "?", line);
        }
    }
}

__global__ void andes_track_print_sites_kernel() {
    AllocTracker& t = alloc_tracker_singleton::instance();
    unsigned long long tid    = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long n_sites = t.site_mask + 1;
    for (unsigned long long i = tid; i < n_sites; i += stride) {
        if (t.sites[i].key == 0ULL) continue;
        printf("[andes/track]   site %s:%d  count=%llu  bytes=%llu\n",
               t.sites[i].file ? t.sites[i].file : "?",
               t.sites[i].line,
               t.sites[i].count, t.sites[i].bytes);
    }
}

}  // anonymous

__host__ inline unsigned long long report_leaks(unsigned int max_print) {
    AllocTracker t = alloc_tracker_singleton::read_instance();
    if (t.slots == nullptr) return 0;
    cudaDeviceSynchronize();

    // Stats are already in t (read out of managed memory).
    fprintf(stderr,
            "[andes/track] STATS: peak live = %llu allocations, %llu bytes\n",
            t.peak_count, t.peak_bytes);
    if (t.live_count > 0) {
        fprintf(stderr,
                "[andes/track]        currently live = %llu allocations, %llu bytes\n",
                t.live_count, t.live_bytes);
    }

    // Reset site table (host can write through managed memory before kernel).
    unsigned long long n_sites = t.site_mask + 1;
    cudaMemset(t.sites, 0, (size_t)n_sites * sizeof(LeakSiteSlot));

    unsigned long long *count = nullptr, *bytes = nullptr;
    unsigned int* printed = nullptr;
    cudaMallocManaged((void**)&count, sizeof(*count));
    cudaMallocManaged((void**)&bytes, sizeof(*bytes));
    cudaMallocManaged((void**)&printed, sizeof(*printed));
    *count = 0; *bytes = 0; *printed = 0;

    int threads = 256;
    unsigned long long blocks_ull = (t.capacity + threads - 1) / threads;
    if (blocks_ull > 4096ULL) blocks_ull = 4096ULL;
    int blocks = (int)blocks_ull;
    if (blocks < 1) blocks = 1;

    if (max_print > 0) {
        fprintf(stderr, "[andes/track] sample of %u individual leaks:\n", max_print);
    }
    andes_track_aggregate_kernel<<<blocks, threads>>>(count, bytes, printed, max_print);
    cudaDeviceSynchronize();

    unsigned long long leak_count = *count;
    unsigned long long leak_bytes = *bytes;
    unsigned int       printed_n  = *printed;

    if (leak_count == 0) {
        fprintf(stderr, "[andes/track] no leaks: every allocation was freed.\n");
    } else {
        fprintf(stderr, "[andes/track] grouped by call site:\n");
        andes_track_print_sites_kernel<<<8, 256>>>();
        cudaDeviceSynchronize();
        fprintf(stderr,
                "[andes/track] LEAK SUMMARY: %llu allocations, %llu bytes "
                "(%u individual entries printed; rest grouped above)\n",
                leak_count, leak_bytes,
                printed_n < max_print ? printed_n : max_print);
    }

    cudaFree(count);
    cudaFree(bytes);
    cudaFree(printed);
    return leak_count;
}

// =========================================================================
// Snapshot / diff API
//
// Bracket a region of code and ask "what did I allocate that I haven't yet
// freed?" without inter-test pollution. Typical use:
//
//   auto snap = andes::take_snapshot();
//   run_thing();
//   auto leaks = andes::diff_against(snap);
//   EXPECT_EQ(leaks, 0);
//
// Implementation: every track_alloc stamps a monotonic sequence number on
// the slot. take_snapshot() reads the current global sequence value (O(1));
// diff_against() runs a device kernel that flags any live slot whose seq
// is greater than the snapshot — i.e. allocated strictly after take_snapshot.
// Address reuse is not a confounder because every alloc gets a fresh seq.
// =========================================================================

struct AllocSnapshot {
    unsigned long long seq;
};

__host__ inline AllocSnapshot take_snapshot() {
    AllocTracker t = alloc_tracker_singleton::read_instance();
    if (t.slots == nullptr) return {0};
    cudaDeviceSynchronize();
    return { t.alloc_seq };
}

namespace {

__global__ void andes_track_diff_kernel(unsigned long long snap_seq,
                                                unsigned long long* out_count,
                                                unsigned long long* out_bytes,
                                                unsigned int* out_printed,
                                                unsigned int max_print) {
    AllocTracker& t = alloc_tracker_singleton::instance();
    unsigned long long tid    = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = tid; i < t.capacity; i += stride) {
        unsigned long long k = t.slots[i].key;
        if (k == ANDES_TRACK_EMPTY || k == ANDES_TRACK_TOMBSTONE) continue;
        unsigned long long s = t.slots[i].seq;
        if (s <= snap_seq) continue;  // existed at or before snapshot
        unsigned long long sz = t.slots[i].size;
        atomicAdd(out_count, 1ULL);
        atomicAdd(out_bytes, sz);
        unsigned int idx = atomicAdd(out_printed, 1u);
        if (idx < max_print) {
            const char* file = t.slots[i].file ? t.slots[i].file : "?";
            int line = t.slots[i].line;
            printf("[andes/track]   diff leak: ptr=0x%llx size=%llu at %s:%d (seq=%llu)\n",
                   k, sz, file, line, s);
        }
    }
}

}  // anonymous

__host__ inline unsigned long long diff_against(AllocSnapshot snap, unsigned int max_print = 16) {
    AllocTracker t = alloc_tracker_singleton::read_instance();
    if (t.slots == nullptr) return 0;
    cudaDeviceSynchronize();

    unsigned long long *count = nullptr, *bytes = nullptr;
    unsigned int* printed = nullptr;
    cudaMallocManaged((void**)&count, sizeof(*count));
    cudaMallocManaged((void**)&bytes, sizeof(*bytes));
    cudaMallocManaged((void**)&printed, sizeof(*printed));
    *count = 0; *bytes = 0; *printed = 0;

    int threads = 256;
    unsigned long long blocks_ull = (t.capacity + threads - 1) / threads;
    if (blocks_ull > 4096ULL) blocks_ull = 4096ULL;
    int blocks = (int)blocks_ull;
    if (blocks < 1) blocks = 1;

    andes_track_diff_kernel<<<blocks, threads>>>(snap.seq, count, bytes, printed, max_print);
    cudaDeviceSynchronize();

    unsigned long long leak_count = *count;
    unsigned long long leak_bytes = *bytes;
    unsigned int       printed_n  = *printed;

    if (leak_count == 0) {
        fprintf(stderr,
                "[andes/track] DIFF: 0 new allocations since snapshot (seq=%llu).\n",
                snap.seq);
    } else {
        fprintf(stderr,
                "[andes/track] DIFF: %llu new allocations, %llu bytes since snapshot "
                "(seq=%llu, current=%llu, %u printed)\n",
                leak_count, leak_bytes, snap.seq, t.alloc_seq,
                printed_n < max_print ? printed_n : max_print);
    }

    cudaFree(count);
    cudaFree(bytes);
    cudaFree(printed);
    return leak_count;
}

__host__ inline void destroy_alloc_tracker() {
    AllocTracker t = alloc_tracker_singleton::read_instance();
    if (t.slots != nullptr) {
        cudaFree(t.slots);
        t.slots = nullptr;
    }
    if (t.sites != nullptr) {
        cudaFree(t.sites);
        t.sites = nullptr;
    }
    t.capacity = 0;
    t.mask = 0;
    t.site_mask = 0;
    t.live_count = t.live_bytes = t.peak_count = t.peak_bytes = 0;
    t.alloc_seq = 0;
    alloc_tracker_singleton::write_instance(t);
    _track_detail::tracker_live_flag() = false;
}

}  // namespace andes

#endif  // ANDES_TRACK_ALLOCS

#endif  // ANDES_ALLOC_TRACKER_CUH
