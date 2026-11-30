// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file frontier.cuh
 * @brief Double-buffered frontier operation for high-throughput recursive patterns
 *
 * Implements the frontier() flow operator, which bypasses the executor's
 * round-trip overhead by maintaining a double-buffered queue of work items
 * on the GPU. Each round, a typed kernel processes the current buffer while
 * threads write new work items into the next buffer via ctx.spawn() or
 * ctx.reserve()/ctx.write(). A lightweight controller kernel swaps buffers
 * and relaunches via CDP2 cudaStreamTailLaunch.
 *
 * Key features:
 * - Zero per-task allocation (no global_malloc per work item)
 * - No executor round-trip between frontier rounds
 * - Typed kernel — no virtual dispatch
 * - Automatic buffer cleanup when frontier drains
 * - Per-entry continuation into the flow chain for non-killed entries
 *
 * @see wave.cuh for the serial wavefront variant
 */
#ifndef ANDES_FRONTIER_CUH
#define ANDES_FRONTIER_CUH

#include <gpu_error/gpu_singleton.cuh>
#include <andes/utils/flow_profile.cuh>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/warp_atomic.cuh>
#include <andes/utils/stop_token.cuh>
#include <andes/utils/owned_span.cuh>
#include <andes/utils/coro.cuh>
#include <andes/utils/frontier_grow_warn.cuh>

namespace andes {

// Defined in core/task.cuh; complete wherever a frontier functor is instantiated.
template<uint32_t BS> struct LightBlockTeam;
template<uint32_t N> struct LightTileTeam;

// Forward declarations
struct ReducerMetadataBase;

/**
 * @brief Control block for double-buffered frontier.
 *
 * Allocated once via Gallatin. Holds two arg buffers, counts, and
 * continuation metadata. Freed automatically when the frontier drains.
 */
// Growable frontier buffers. Each of the two buffers is a list of segments:
// segment 0 is the primary block of `capacity` (C) entries; segment k >= 1
// covers [C * 2^(k-1), C * 2^k). Segments past 0 are carved on demand, in
// order, by the first writer that needs them, from a growth POOL with one
// atomic bump -- the frontier kernel never calls the allocator, which would
// put Gallatin's register footprint into every frontier kernel (measured: 38
// -> 156 registers). Headroom: a capacity hint below
// ANDES_FRONTIER_INITIAL_POOL_ENTRIES gets that many entries of growth for the
// seed round; once any round outgrows the primary capacity, the controller
// keeps room for ANDES_FRONTIER_GROWTH_FACTOR x the last round's entry count
// before every round (allocating a bigger pool when needed). So a frontier
// grows by up to that factor per round; a capacity that is an upper bound
// never allocates growth memory. Segments stay allocated across rounds; pools are freed when the
// frontier drains. If a segment cannot be carved, the buffer's `limit` drops
// to that segment's first index: entries at or past it are dropped and
// counted, and the next round is clamped to it, so a round never reads an
// unwritten or unbacked slot.
static constexpr uint32_t FRONTIER_MAX_SEGS = 33;   // C * 2^32 > any u32 index
static constexpr uint32_t FRONTIER_MAX_POOLS = 48;
// Spill list (overflow path): fixed-size chunks from Gallatin (no single huge
// allocation), up to FRONTIER_SPILL_MAX_CHUNKS of them (1 GiB).
static constexpr uint32_t FRONTIER_SPILL_CHUNK_BYTES = 1u << 20;
static constexpr uint32_t FRONTIER_SPILL_MAX_CHUNKS = 1024;
static constexpr unsigned long long FRONTIER_PAUSE_BIT = 1ull << 63;
#ifndef ANDES_FRONTIER_PAUSE_MIN_BLOCKS
#define ANDES_FRONTIER_PAUSE_MIN_BLOCKS 1024u   // rounds with more blocks claim entry ranges by ticket (pausable)
#endif
#ifndef ANDES_FRONTIER_SPILL_RESERVE_BYTES
#define ANDES_FRONTIER_SPILL_RESERVE_BYTES (64ull << 20)   // spill reserve (whole 1 MiB chunks), shared by the program's frontiers
#endif
#ifndef ANDES_FRONTIER_GROWTH_FACTOR
#define ANDES_FRONTIER_GROWTH_FACTOR 4
#endif
#ifndef ANDES_FRONTIER_INITIAL_POOL_ENTRIES
#define ANDES_FRONTIER_INITIAL_POOL_ENTRIES 65536   // growth headroom before the first controller run
#endif

namespace frontier_detail {
// Segment index and offset of entry idx for primary capacity C.
__device__ __forceinline__ uint32_t seg_of(uint64_t idx, uint64_t C) {
    const uint64_t q = idx / C;
    return q == 0 ? 0u : 64u - (uint32_t)__clzll(q);
}
__host__ __device__ __forceinline__ uint64_t seg_start(uint32_t k, uint64_t C) { return k == 0 ? 0 : (C << (k - 1)); }
__host__ __device__ __forceinline__ uint64_t seg_size(uint32_t k, uint64_t C) { return k == 0 ? C : (C << (k - 1)); }
// Sentinels in a segment slot: being allocated / allocation failed.
template <typename T> __device__ __forceinline__ T* seg_busy() { return reinterpret_cast<T*>(uintptr_t(1)); }
template <typename T> __device__ __forceinline__ T* seg_failed() { return reinterpret_cast<T*>(uintptr_t(2)); }
template <typename T> __device__ __forceinline__ bool seg_valid(T* p) { return reinterpret_cast<uintptr_t>(p) > 2u; }
template <typename T> __device__ __forceinline__ T* seg_load(T** slot) {
    return reinterpret_cast<T*>(atomicAdd(reinterpret_cast<unsigned long long*>(slot), 0ull));
}
}  // namespace frontier_detail

/// Entries dropped because a frontier could not grow (Gallatin out of memory),
/// summed over all frontiers. Read with andes::frontier_dropped().
template <int = 0> __device__ unsigned long long frontier_dropped_total = 0;

/// Host: entries dropped by frontiers since the last call (resets the counter).
/// A non-zero value means some frontier round lost work.
__host__ inline unsigned long long frontier_dropped(bool reset = true) {
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, frontier_dropped_total<0>, sizeof(v));
    if (reset) { const unsigned long long z = 0; cudaMemcpyToSymbol(frontier_dropped_total<0>, &z, sizeof(z)); }
    return v;
}

/// Frontier rounds that paused because the next buffer could not hold an entry
/// and resumed after growing it (summed over all frontiers). Read with
/// andes::frontier_resumes(); the pause itself is lossless.
template <int = 0> __device__ unsigned long long frontier_resumes_total = 0;
__host__ inline unsigned long long frontier_resumes(bool reset = true) {
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, frontier_resumes_total<0>, sizeof(v));
    if (reset) { const unsigned long long z = 0; cudaMemcpyToSymbol(frontier_resumes_total<0>, &z, sizeof(z)); }
    return v;
}

namespace frontier_detail {
// owned_span arguments of a frontier entry (utils/owned_span.cuh): the entry
// owns one reference of each; these drop / add references for a whole pack.
template <typename AP> struct pack_spans : std::false_type {};
template <typename... A> struct pack_spans<ArgPack<A...>> : owned_span_detail::pack_has_span<A...> {};
template <std::size_t I, typename... A>
__device__ __forceinline__ void span_ref_one(const ArgPack<A...>& p, int delta) {
    using E = std::decay_t<pack_element_t<I, A...>>;
    if constexpr (is_owned_span<E>::value) {
        if (delta < 0) p.template get<I>().release();
        else for (int d = 0; d < delta; ++d) p.template get<I>().retain();
    }
}
template <typename... A, std::size_t... Is>
__device__ __forceinline__ void span_ref_all(const ArgPack<A...>& p, int delta, std::index_sequence<Is...>) {
    (span_ref_one<Is>(p, delta), ...);
}
// Entries that are coroutines (a single argument derived from andes::coro_state):
// after a stop they get one drain round in which they run and can checkpoint.
template <typename AP> struct pack_is_coro : std::false_type {};
template <typename T> struct pack_is_coro<ArgPack<T>> : std::is_base_of<coro_state, std::decay_t<T>> {};

template <typename... A>
__device__ __forceinline__ void release_spans(const ArgPack<A...>& p) {
    if constexpr (owned_span_detail::pack_has_span<A...>::value) span_ref_all(p, -1, std::index_sequence_for<A...>{});
}
template <typename... A>
__device__ __forceinline__ void retain_spans(const ArgPack<A...>& p, int times) {
    if constexpr (owned_span_detail::pack_has_span<A...>::value) if (times > 0) span_ref_all(p, times, std::index_sequence_for<A...>{});
}
}  // namespace frontier_detail

// A frontier with .saturate (block size 1, not a coroutine) launches its
// kernels with the functor wrapped in fold_fn, which selects the folding
// context (FrontierFoldContext) at compile time; every other frontier keeps its
// functor type and kernels exactly as before.
namespace frontier_detail {
template <typename F> struct fold_fn { F f; };
template <typename F> struct is_fold_fn : std::false_type {};
template <typename F> struct is_fold_fn<fold_fn<F>> : std::true_type {};
template <typename F> struct fold_inner { using type = F; };
template <typename F> struct fold_inner<fold_fn<F>> { using type = F; };
template <typename F> __device__ __forceinline__ const F& inner_fn(const F& f) { return f; }
template <typename F> __device__ __forceinline__ const F& inner_fn(const fold_fn<F>& f) { return f.f; }
}  // namespace frontier_detail

#ifndef ANDES_FOLD_STACK_BYTES
#define ANDES_FOLD_STACK_BYTES 1024
#endif

namespace frontier_detail {
// Spill reserve cache: frontier launches reuse one reserve instead of allocating
// and freeing it every launch (that cost fibonacci ~9%, sssp ~2%). One per
// program (gpu_singleton). A frontier takes it with one CAS at launch and gives
// it back, with any top-ups, at drain; a frontier that finds it in use gets a
// private reserve. Chunks are raw 1 MiB blocks, so any entry type can use them.
struct SpillCache {
    void* chunk[FRONTIER_SPILL_MAX_CHUNKS];
    unsigned int ready;              // chunks [0, ready) are allocated
    unsigned int busy;               // a frontier holds the cache
    unsigned long long generation;   // allocator generation the chunks came from
};
__device__ __forceinline__ SpillCache& spill_cache() { return gpu_error::gpu_singleton<SpillCache>::instance(); }
}  // namespace frontier_detail

template<typename ArgPackType>
struct FrontierControlBlock {
    ArgPackType* buffers[2];          // primary segment of each buffer (== segs[b][0])
    ArgPackType* segs[2][FRONTIER_MAX_SEGS];
    uint32_t counts[2];
    uint32_t limit[2];                // first index the buffer cannot hold (0xFFFFFFFF = unlimited)
    uint32_t capacity;                // primary segment size C (the capacity functor's value)
    uint32_t active;
    uint32_t round;                   // rounds completed so far (ctx.round())
    uint32_t release_only;            // set by the controller after a stop: the round only releases owned_spans
    uint32_t grew;                    // a round has outgrown the primary capacity: provision growth headroom
    stop_state* stop;                 // the flow's effective stop scope (nullptr = none)
    // Growth pool (see above): segments are carved from `pool` by one atomic bump.
    char* pool;
    unsigned long long pool_cap;
    unsigned long long pool_used;
    char* pools[FRONTIER_MAX_POOLS];  // every pool allocated so far (freed at drain)
    uint32_t n_pools;

    // Entry idx of buffer b (idx below the buffer's clamped count, so backed).
    __device__ __noinline__ ArgPackType& at_grown(uint32_t b, uint64_t idx) {
        const uint32_t k = frontier_detail::seg_of(idx, capacity);
        return segs[b][k][idx - frontier_detail::seg_start(k, capacity)];
    }
    __device__ __forceinline__ ArgPackType& at(uint32_t b, uint64_t idx) {
        return idx < capacity ? buffers[b][idx] : at_grown(b, idx);
    }

    // Segment k of buffer b, allocating it (and every lower segment) if needed.
    // nullptr when an allocation failed; the buffer's limit is then lowered to
    // the failed segment's first index.
    __device__ ArgPackType* segment(uint32_t b, uint32_t k) {
        using namespace frontier_detail;
        ArgPackType* p = nullptr;
        for (uint32_t j = 1; j <= k; ++j) {
            ArgPackType** slot = &segs[b][j];
            p = seg_load(slot);
            if (!seg_valid(p)) {
                if (p == nullptr &&
                    atomicCAS(reinterpret_cast<unsigned long long*>(slot), 0ull,
                              reinterpret_cast<unsigned long long>(seg_busy<ArgPackType>())) == 0ull) {
                    const unsigned long long bytes = (seg_size(j, capacity) * sizeof(ArgPackType) + 15ull) & ~15ull;
                    const unsigned long long off = atomicAdd(&pool_used, bytes);
                    p = (pool != nullptr && off + bytes <= pool_cap) ? reinterpret_cast<ArgPackType*>(pool + off) : nullptr;
                    if (p == nullptr) {
                        p = seg_failed<ArgPackType>();
                        const uint64_t st = seg_start(j, capacity);
                        atomicMin(&limit[b], st > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)st);
                    }
                    __threadfence();
                    atomicExch(reinterpret_cast<unsigned long long*>(slot), reinterpret_cast<unsigned long long>(p));
                } else {
                    while ((p = seg_load(slot)) == seg_busy<ArgPackType>()) __nanosleep(64);
                }
                if (!seg_valid(p)) return nullptr;
            }
        }
        return p;
    }

    // Store entry idx of buffer b past the primary segment (the caller handles
    // idx < capacity); false when it cannot be held. A dropped entry gives up
    // its owned_span references.
    // Out of line on purpose: inlined into every write/spawn it slowed sssp's
    // hot neighbor loop by 8% (d4067), although it is almost never taken.
    __device__ __noinline__ bool store_grown(uint32_t b, uint64_t idx, const ArgPackType& v) {
        if (idx >= *reinterpret_cast<volatile uint32_t*>(&limit[b])) return spill_store(v);
        const uint32_t k = frontier_detail::seg_of(idx, capacity);
        ArgPackType* seg = segment(b, k);
        if (seg == nullptr) return spill_store(v);
        seg[idx - frontier_detail::seg_start(k, capacity)] = v;
        return true;
    }
    __device__ __forceinline__ bool store(uint32_t b, uint64_t idx, const ArgPackType& v) {
        if (idx < capacity) { buffers[b][idx] = v; return true; }
        return store_grown(b, idx, v);
    }

    // Controller: entries buffer b holds without carving new segments.
    __device__ unsigned long long backed(uint32_t b) const {
        unsigned long long n = capacity;
        for (uint32_t k = 1; k < FRONTIER_MAX_SEGS && frontier_detail::seg_valid(segs[b][k]); ++k)
            n += frontier_detail::seg_size(k, capacity);
        return n;
    }
    // Controller: make sure buffer b can grow to `want` entries this round
    // (a new, bigger pool when the current one's free space is short).
    // Controller: make sure buffer b can grow to `want` entries this round
    // (a new, bigger pool when the current one's free space is short). The
    // estimate (2x the gap) can be short of the next whole segment; a round
    // that then outgrows its room pauses / spills and the slow controller
    // grows it exactly (ensure_growth_exact) -- nothing is lost, and this step,
    // on the path between every two rounds, stays as it was.
    __device__ void ensure_growth(uint32_t b, unsigned long long want) {
        const unsigned long long have = backed(b);
        if (want <= have) return;
        // Segments are powers of two: carving up to `want` may take ~2x the gap.
        const unsigned long long need = 2ull * (want - have) * sizeof(ArgPackType) + 16ull * FRONTIER_MAX_SEGS;
        grow_pool(need);
    }
    // Slow controller (a round paused / spilled): room for exactly the segments
    // still to carve up to `want`; if the doubled pool cannot be had, exactly
    // that much.
    __device__ __noinline__ void ensure_growth_exact(uint32_t b, unsigned long long want) {
        const unsigned long long have = backed(b);
        if (want <= have) return;
        uint32_t k0 = 1;
        while (k0 < FRONTIER_MAX_SEGS && frontier_detail::seg_valid(segs[b][k0])) ++k0;
        const uint32_t k1 = frontier_detail::seg_of(want - 1, capacity);
        unsigned long long need = 16ull * FRONTIER_MAX_SEGS;
        for (uint32_t k = k0; k <= k1 && k < FRONTIER_MAX_SEGS; ++k)
            need += (frontier_detail::seg_size(k, capacity) * sizeof(ArgPackType) + 15ull) & ~15ull;
        if (!grow_pool(need) && pool != nullptr) {
            // grow_pool kept the old pool: retry with exactly `need`.
            if (n_pools < FRONTIER_MAX_POOLS) {
                char* p = static_cast<char*>(andes::global_malloc(need));
                if (p != nullptr) { pools[n_pools++] = p; pool = p; pool_cap = need; pool_used = 0; }
            }
        }
    }
    // A pool with `need` free bytes: true if one is there (now or newly allocated).
    __device__ bool grow_pool(unsigned long long need) {
        const unsigned long long used = pool_used < pool_cap ? pool_used : pool_cap;
        if (pool != nullptr && pool_cap - used >= need) return true;
        if (n_pools >= FRONTIER_MAX_POOLS) return false;
        unsigned long long cap = pool_cap * 2ull;
        if (cap < need) cap = need;
        char* p = static_cast<char*>(andes::global_malloc(cap));
        if (p == nullptr) return false;           // keep the old pool; the round pauses / spills
        pools[n_pools++] = p;
        pool = p; pool_cap = cap; pool_used = 0;
        return true;
    }
    // Entries one spill chunk holds.
    static constexpr uint32_t spill_per_chunk = FRONTIER_SPILL_CHUNK_BYTES / (uint32_t)sizeof(ArgPackType);
    static_assert(spill_per_chunk >= 1, "frontier entry larger than a 1 MiB spill chunk");

    // Controller / launch: make sure the spill reserve holds `entries` entries
    // (whole chunks, from Gallatin). Runs only outside the frontier kernel, so
    // the kernel never calls an allocator. False if a chunk could not be had
    // (the reserve keeps what it has).
    __device__ __noinline__ bool reserve_spill(unsigned long long entries) {
        unsigned long long want = (entries + spill_per_chunk - 1) / spill_per_chunk;
        if (want > FRONTIER_SPILL_MAX_CHUNKS) want = FRONTIER_SPILL_MAX_CHUNKS;
        while (spill_ready < want) {
            void* p = andes::global_malloc(FRONTIER_SPILL_CHUNK_BYTES);
            if (p == nullptr) return false;
            spill[spill_ready] = p;
            __threadfence();
            spill_ready = spill_ready + 1;
        }
        return true;
    }
    // Launch: take the program's cached reserve if it is free (else start a
    // private one), then make sure it holds ANDES_FRONTIER_SPILL_RESERVE_BYTES.
    __device__ __noinline__ void acquire_spill_reserve() {
        auto& cache = frontier_detail::spill_cache();
        spill_cached = 0;
        spill_ready = 0;
        spill = nullptr;
        if (atomicCAS(&cache.busy, 0u, 1u) == 0u) {
            __threadfence();
            const unsigned long long gen = andes::allocator_generation::current();
            if (cache.generation != gen) {          // allocator re-created: the old chunks are gone
                cache.ready = 0;
                cache.generation = gen;
            }
            spill = cache.chunk;
            spill_ready = cache.ready;
            spill_cached = 1;
        } else {
            spill = static_cast<void**>(andes::global_malloc(sizeof(void*) * FRONTIER_SPILL_MAX_CHUNKS));
            if (spill == nullptr) return;           // no reserve: a spill traps with the usual message
        }
        reserve_spill((unsigned long long)ANDES_FRONTIER_SPILL_RESERVE_BYTES / sizeof(ArgPackType));
    }
    // Drain: give the reserve back to the cache (with any top-ups), or free a
    // private one (out of line).
    __device__ __noinline__ void free_spill() {
        if (spill_cached) {
            auto& cache = frontier_detail::spill_cache();
            cache.ready = spill_ready;
            __threadfence();
            atomicExch(&cache.busy, 0u);
        } else if (spill != nullptr) {
            for (uint32_t k = 0; k < spill_ready; ++k) andes::global_free(spill[k]);
            andes::global_free(spill);
        }
        spill = nullptr;
        spill_ready = 0;
        spill_cached = 0;
    }

    // Continuation metadata
    void* task_path;
    void* executor;
    void* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    void* parent_reducer_ptr;
    uint32_t smem_bytes;
    uint32_t max_blocks;
    // Undersaturation coarsening width, threaded from frontier_holder::saturate.
    // 0 = off; 0xFFFFFFFF = auto (round width < one GPU wave); else a manual W.
    uint32_t saturate;
    // ~one GPU wave of TASKS = num_sms × (ExecBlockSize/BlockSize). Computed once
    // at launch; the auto (.saturate()) threshold. NOTE: NOT max_blocks (which is
    // num_sms × oversubscription cap) — this is num_sms × tasks/block, matching
    // the recurse frontier gate.
    uint32_t wave;
    // Last-block-done ticket for rounds whose grid is small enough to run the
    // controller step inline (see ANDES_FRONTIER_INLINE_CTRL_MAX_BLOCKS).
    uint32_t blocks_done;
    // Spill (the overflow path): an entry the next buffer cannot store (the
    // buffer could not grow in time) goes to a spill list instead of being
    // dropped; the controller appends the spilled entries to the next round.
    // The list is a table of 1 MiB chunks (spill_per_chunk entries each). The
    // chunks are a RESERVE allocated from Gallatin outside the frontier kernel:
    // at launch (ANDES_FRONTIER_SPILL_RESERVE_BYTES; reused across launches
    // through frontier_detail::spill_cache()) and by the controller, which tops
    // it up to twice any round's spill. The kernel only uses chunks
    // that are already there: any allocator call in the frontier kernel's call
    // graph, even out of line, raises every frontier kernel's registers
    // (Gallatin: 62 -> 166 on fibonacci, karatsuba +6% time).
    void** spill;                     // chunk table (the cache's, or a private one)
    uint32_t spill_ready;             // chunks [0, spill_ready) are allocated
    uint32_t spill_cached;            // the reserve is the program's spill cache (given back at drain)
    uint32_t spill_n;                 // entries spilled this round
    // Pause / resume (see frontier_kernel): every block of a round claims its
    // range of entries with one atomic ticket; the first spill sets
    // FRONTIER_PAUSE_BIT in it, so every block claiming later skips its range.
    // The skipped blocks are exactly the tickets >= resume_ticket (a suffix),
    // and the controller resumes the SAME round from there once it has grown
    // the next buffer -- no entry runs twice, none is skipped.
    unsigned long long ticket;
    uint32_t resume_ticket;           // first skipped ticket (0xFFFFFFFF = none)
    uint32_t resume_base;             // first entry of this launch of the round
    uint32_t cur_n;                   // entries of the round being run
    uint32_t cur_round_info;          // its round_info (kernel argument)
    // Executor round of the task that launched the frontier. The frontier (a
    // chain of tail launches under that task) completes before the executor's
    // next round, so per-entry continuations are submitted for that round --
    // the queue the next round runs. (They used to go to round 0's queue: for a
    // frontier launched in a round not divisible by 3 they then ran rounds
    // later, after a close's continuation had already freed its metadata, and
    // each late batch closed again.)
    uint32_t launch_round;

    // Spill entry v into the reserve. Never drops it: if this round's spill
    // outgrows the reserve the kernel reports and traps.
    __device__ __noinline__ bool spill_store(const ArgPackType& v) {
        const uint32_t i = atomicAdd(&spill_n, 1u);
        const uint32_t k = i / spill_per_chunk;
        atomicOr(&ticket, FRONTIER_PAUSE_BIT);   // pause the round: no new blocks start
        if (k >= *reinterpret_cast<volatile uint32_t*>(&spill_ready)) {
            printf("andes frontier: spill reserve exhausted at entry %u (%llu entries, %u MiB reserved); "
                   "raise ANDES_FRONTIER_SPILL_RESERVE_BYTES\n",
                   i, (unsigned long long)spill_ready * spill_per_chunk, spill_ready);
            __trap();
        }
        static_cast<ArgPackType*>(spill[k])[i - k * spill_per_chunk] = v;
        return true;
    }
    // Spilled entry i (controller / copy kernel).
    __device__ ArgPackType& spilled(uint32_t i) {
        const uint32_t k = i / spill_per_chunk;
        return static_cast<ArgPackType*>(spill[k])[i - k * spill_per_chunk];
    }
};

namespace frontier_detail {
// Controller: append the n spilled entries to buffer b at [base, base + n).
template<typename ArgPackType>
__global__ void spill_copy_kernel(FrontierControlBlock<ArgPackType>* control, uint32_t b, uint32_t base, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) control->at(b, (uint64_t)base + i) = control->spilled(i);
}

// Controller: the stored prefix of buffer b (its reservations, clamped to its
// limit) plus this round's spill, appended behind it (grown here, outside the
// frontier kernel; the copy is a tail launch, so it completes before the next
// launch of the frontier). `more` = entries still to run that will write into
// b (a resumed round), for growth headroom. Returns the new entry count.
// Traps (never drops) if the buffer cannot grow.
// Out of line: inlined into the controller it doubled the controller's code on
// the critical path between rounds (measured +0.5% on fibonacci) for a path
// that almost never runs.
template<typename ArgPackType>
__device__ __noinline__ uint32_t append_spill(FrontierControlBlock<ArgPackType>* control, uint32_t b, uint32_t more) {
    uint32_t stored = control->counts[b];
    const uint32_t lim = control->limit[b];
    if (stored > lim) stored = lim;
    const uint32_t n_spill = control->spill_n;
    control->spill_n = 0u;
    // A round that spilled may spill as much again: keep twice that in reserve.
    if (n_spill != 0u) control->reserve_spill(2ull * n_spill);
    // Retry growth from a clean state: failed segments / the lowered limit.
    control->limit[b] = 0xFFFFFFFFu;
    for (uint32_t k = 1; k < FRONTIER_MAX_SEGS && control->segs[b][k] != nullptr; ++k)
        if (control->segs[b][k] == seg_failed<ArgPackType>()) control->segs[b][k] = nullptr;
    const unsigned long long total = (unsigned long long)stored + n_spill;
    if (total > 0xFFFFFFFFull) {
        printf("andes frontier: a round would exceed 2^32 entries\n");
        __trap();
    }
    const uint32_t cap = control->capacity;
    const unsigned long long want = total + (unsigned long long)more * ANDES_FRONTIER_GROWTH_FACTOR;
    if (want > cap) {
        control->grew = 1u;
        control->ensure_growth_exact(b, want);
    }
    if (total > cap) frontier_warn::note_grew();
    if (total > cap && control->segment(b, seg_of(total - 1, cap)) == nullptr) {
        // The headroom did not fit: grow to exactly what this round holds.
        control->limit[b] = 0xFFFFFFFFu;
        for (uint32_t k = 1; k < FRONTIER_MAX_SEGS && control->segs[b][k] != nullptr; ++k)
            if (control->segs[b][k] == seg_failed<ArgPackType>()) control->segs[b][k] = nullptr;
        control->ensure_growth_exact(b, total);
        if (control->segment(b, seg_of(total - 1, cap)) == nullptr) {
            printf("andes frontier: cannot grow the frontier to %llu entries (allocation failed; %u pools, "
                   "pool %llu/%llu bytes, entry %u bytes)\n", total, control->n_pools,
                   control->pool_used, control->pool_cap, (unsigned)sizeof(ArgPackType));
            __trap();
        }
    }
    if (n_spill != 0u)
        spill_copy_kernel<ArgPackType><<<(n_spill + 255u) / 256u, 256, 0, cudaStreamTailLaunch>>>(control, b, stored, n_spill);
    return (uint32_t)total;
}

// Controller, end of a round that spilled (it did not pause, or nothing was
// skipped): the next round is the `stored` prefix of buffer b plus the spill.
// A stopped flow skips the spilled entries like the rest of the round.
template<typename ArgPackType>
__device__ __noinline__ uint32_t finish_spill(FrontierControlBlock<ArgPackType>* control, uint32_t b,
                                              uint32_t stored, bool stopping) {
    if (stopping) {
        const uint32_t n_spill = control->spill_n;
        if (!control->release_only) stop_detail::note_skipped(control->stop, n_spill);
        if constexpr (pack_spans<ArgPackType>::value)
            for (uint32_t i = 0; i < n_spill; ++i) release_spans(control->spilled(i));
        control->spill_n = 0u;
        return stored;
    }
    control->counts[b] = stored;
    return append_spill(control, b, 0u);
}
}  // namespace frontier_detail

/**
 * @brief Lightweight context for frontier functors.
 *
 * Provides spawn() to write children into the next frontier buffer.
 */
template<uint32_t BlockSize, typename ArgPackType>
struct FrontierContext {
    smem_allocator shared_allocator;
    uint64_t my_tid;
    uint32_t block_id;
    bool filter_passed;

    // Next buffer write target (control->counts/limit/segs of buffer next_b)
    FrontierControlBlock<ArgPackType>* control;
    uint32_t next_b;
    uint32_t* next_count_ptr;
    ArgPackType* next_primary;        // == control->buffers[next_b] (fast path, in registers)
    uint32_t primary_cap;             // == control->capacity
    __device__ __forceinline__ bool put(uint64_t idx, const ArgPackType& v) {
        if (idx < primary_cap) { next_primary[idx] = v; return true; }
        return control->store_grown(next_b, idx, v);
    }

    // Undersaturation coarsening signal (seeded per round by frontier_kernel).
    // frontier_width = this round's entry count; wave = ~one GPU wave of tasks;
    // saturate = the .saturate<W>() config (0 off, 0xFFFFFFFF auto).
    uint32_t frontier_width_ = 0;
    uint32_t wave = 0;
    uint32_t saturate = 0;
    uint32_t round_ = 0;

    static constexpr uint32_t block_size = BlockSize;

    __device__ uint64_t get_task_id() const { return my_tid; }
    __device__ uint32_t get_block_rank() const { return block_id; }
    __device__ void kill_task() { filter_passed = false; }

    // True when this round is too THIN to justify a round-trip, so the functor
    // should expand this entry's descendants LOCALLY (a serial mini-frontier)
    // instead of ctx.spawn()-ing them. This is the frontier analog of recurse's
    // ctx.saturated(), but the comparison is INVERTED — recurse coarsens when
    // OVER-saturated (stop over-spawning); a frontier's launch overhead only
    // bites when UNDER-saturated (a thin round still pays a full kernel +
    // controller launch). Configured on the operator via .saturate<W>() /
    // .saturate(); this is a pure accessor over operator config + round width.
    //
    // SAFE only for tree / DAG-free expansions where each node is reached once.
    // A graph BFS with a shared visited-set must NOT local-expand: a thread
    // draining descendants serially cannot see other threads' concurrent
    // visited marks, so it would re-visit / duplicate. Calling .saturate() is
    // the user asserting the expansion is fold-safe.
    __device__ bool undersaturated() const {
        return (saturate == 0xFFFFFFFFu) ? (frontier_width_ < wave)
             : (saturate != 0)           ? (frontier_width_ < saturate)
             :                             false;
    }

    // The OVER-saturation partner to undersaturated(), and the DIRECT analog of
    // recurse's ctx.saturated(): true once this round's frontier is WIDE enough
    // to fill the GPU. For a FAN-OUT tree (n_queens, backtracking search) the
    // frontier is thin only near the root and wide everywhere else, so the win
    // is the reverse of a chain's — once saturated, stop spawning and let each
    // thread finish its subtree with a LOCAL DFS. That drops the frontier's
    // per-node cost on the wide rounds: no buffer round-trips, no per-child
    // atomicAdd on next_count. This is the classic hybrid BFS→DFS switch.
    //
    // Same fold-safety rule as undersaturated(): safe for tree/DAG-free search
    // (each node reached once); calling .saturate() asserts it.
    __device__ bool saturated() const {
        return (saturate == 0xFFFFFFFFu) ? (frontier_width_ >= wave)
             : (saturate != 0)           ? (frontier_width_ >= saturate)
             :                             false;
    }

    __device__ auto get_block_team() const {
        if constexpr (BlockSize > 1) {
            return cooperative_groups::tiled_partition<BlockSize>(
                cooperative_groups::this_thread_block());
        } else {
            return cooperative_groups::this_thread();
        }
    }

    // Sub-block tile of N threads partitioned off this task's block team.
    template<uint32_t N>
    __device__ auto get_tile_team() const {
        if constexpr (BlockSize > 1) {
            return cooperative_groups::tiled_partition<N>(get_block_team());
        } else {
            return cooperative_groups::this_thread();
        }
    }

    // Light N-wide (N <= 32) sub-warp tile (andes::LightTileTeam): native
    // __syncwarp / __shfl_*_sync instead of a cooperative_groups tile. A task's
    // threads are contiguous and warp-aligned, so its tiles never straddle tasks.
    template<uint32_t N>
    __device__ LightTileTeam<N> get_light_tile_team() const {
        static_assert(N <= 32, "get_light_tile_team<N>(): N must be <= 32 (sub-warp width).");
        static_assert(N <= (BlockSize > 1 ? BlockSize : 1u),
                      "get_light_tile_team<N>(): N must not exceed the frontier's block<N>() size.");
        return LightTileTeam<N>{};
    }

    // Light whole-block team (andes::LightBlockTeam: __syncthreads + a shared
    // broadcast). It syncs the whole CUDA block, so it is only valid when one
    // task spans the block: .block<B>() with B equal to the executor block size.
    template<uint32_t ExpectBS>
    __device__ LightBlockTeam<BlockSize> get_full_block_team() const {
        static_assert(ExpectBS == BlockSize,
            "get_full_block_team<N>(): N must equal the frontier's block<N>() size.");
        andes_assert(blockDim.x == BlockSize,
            "get_full_block_team(): the frontier's block size must equal the executor block size\n");
        return LightBlockTeam<BlockSize>{};
    }

    __device__ void* allocate(uint32_t n_bytes) {
        return shared_allocator.allocate(n_bytes);
    }

    // Team-collective allocation (offset broadcast keeps the pointer shared-provable;
    // see smem_allocator::allocate(n, team)).
    template<typename Group>
    __device__ __forceinline__ void* allocate(uint32_t n_bytes, Group& team) {
        return shared_allocator.allocate(n_bytes, team);
    }

    // ---- introspection -----------------------------------------------------
    /// Entries in the round being processed (the current frontier's width).
    __device__ uint32_t frontier_width() const { return frontier_width_; }
    /// Rounds completed before this one (0 for the seed round).
    __device__ uint32_t round() const { return round_; }
    /// Slots reserved so far in the next frontier (a snapshot: other threads
    /// keep reserving while this round runs).
    __device__ uint32_t next_count() const { return *reinterpret_cast<volatile uint32_t*>(next_count_ptr); }
    /// Entries the next frontier can hold. The buffer grows on demand, so this
    /// is unlimited (0xFFFFFFFF) unless a growth allocation has failed.
    __device__ uint32_t next_capacity() const { return *reinterpret_cast<volatile uint32_t*>(&control->limit[next_b]); }
    /// The capacity functor's value: entries held without growing.
    __device__ uint32_t initial_capacity() const { return control->capacity; }

    // ---- stop scope (utils/stop_token.cuh) ----------------------------------------
    /// True once the flow's stop scope (or an enclosing one) is stopped or past
    /// its deadline. Poll it inside long entries.
    __device__ bool stop_requested() const { return stop_detail::is_stopped(control->stop); }
    __device__ void request_stop() const { stop_detail::request(control->stop); }
    __device__ stop_token get_stop_token() const { return stop_token{control->stop}; }
    __device__ stop_reason get_stop_reason() const { return stop_token{control->stop}.reason(); }

    /**
     * @brief Cooperative yield: end this entry now and continue it in a later
     * round from the given state (re-enqueued as a new entry with these args),
     * so long-running entries work in slices and other entries / flows get the
     * GPU in between. When a stop is pending the entry is NOT re-enqueued: it
     * simply ends. Returns true if it was rescheduled. Implies kill_task().
     */
    template<typename... NewArgs>
    __device__ bool yield(NewArgs... state) {
        kill_task();
        if (stop_requested()) {
            frontier_detail::release_spans(make_arg_pack(state...));
            stop_detail::note_skipped(control->stop, 1ull);
            return false;
        }
        return spawn(state...);
    }

    // ---- writing the next frontier --------------------------------------------
    /**
     * @brief Reserve N slots in the next frontier. Returns the base index; fill
     * them with write(). The frontier grows to hold them.
     */
    __device__ uint32_t reserve(uint32_t n) {
#ifdef ANDES_WARP_AGG_APPEND
        // OpenCilk-reducer / Parlay-collect: coalesce the warp's divergent
        // per-neighbor reservations into ONE atomicAdd on next_count.
        return andes::warp_reserve_any_u32(next_count_ptr, n);
#else
        return atomicAdd(next_count_ptr, n);
#endif
    }

    /**
     * @brief All-or-nothing reservation: reserves [base, base + n) only if the
     * next frontier can hold all of it (growing it first). Returns false and
     * reserves nothing usable otherwise.
     */
    __device__ bool try_reserve(uint32_t n, uint32_t& base) {
        // Grow first, claim second: a request the frontier cannot hold leaves
        // next_count untouched (so it is neither reserved nor counted as dropped).
        uint32_t cur = next_count();
        for (;;) {
            if ((uint64_t)cur + n > next_capacity()) return false;
            if (n != 0) {
                const uint64_t last = (uint64_t)cur + n - 1;
                if (last >= control->capacity &&
                    control->segment(next_b, frontier_detail::seg_of(last, control->capacity)) == nullptr)
                    return false;
            }
            const uint32_t prev = atomicCAS(next_count_ptr, cur, cur + n);
            if (prev == cur) { base = cur; return true; }
            cur = prev;
        }
    }

    /**
     * @brief Team-collective reservation: every member of `team` asks for
     * `my_n` slots (any count, 0 allowed); one atomic for the whole team.
     * Returns this member's base index. All members must call it.
     */
    template<typename Team>
    __device__ uint32_t reserve_team(Team& team, uint32_t my_n) {
        const uint32_t size = team.num_threads(), rank = team.thread_rank();
        uint32_t incl = my_n;
        for (uint32_t o = 1; o < size; o <<= 1) {
            const uint32_t v = team.shfl_up(incl, o);
            if (rank >= o) incl += v;
        }
        const uint32_t total = team.shfl(incl, size - 1);
        uint32_t base = 0;
        if (rank == 0 && total != 0) base = atomicAdd(next_count_ptr, total);
        base = team.shfl(base, 0);
        return base + incl - my_n;
    }

    /**
     * @brief Team-collective all-or-nothing reservation of `n` slots (uniform
     * across the team): rank 0 reserves, everyone gets the same answer.
     */
    template<typename Team>
    __device__ bool try_reserve_team(Team& team, uint32_t n, uint32_t& base) {
        uint32_t b = 0, ok = 0;
        if (team.thread_rank() == 0) ok = try_reserve(n, b) ? 1u : 0u;
        ok = team.shfl(ok, 0);
        base = team.shfl(b, 0);
        return ok != 0;
    }

    /**
     * @brief Write an entry at a previously reserved index. Returns false if
     * the entry could not be stored (the frontier failed to grow; counted in
     * andes::frontier_dropped()).
     */
    template<typename... NewArgs>
    __device__ bool write(uint32_t idx, NewArgs... new_args) {
        return put(idx, make_arg_pack(new_args...));
    }

    /**
     * @brief Spawn a single child into the next frontier. Returns false if it
     * could not be stored (see write()).
     */
    template<typename... NewArgs>
    __device__ bool spawn(NewArgs... new_args) {
#ifdef ANDES_WARP_AGG_APPEND
        // OpenCilk-reducer style: coalesce the warp's single-child spawns into
        // ONE atomicAdd on next_count; each lane still gets a unique slot.
        uint32_t base = andes::warp_coalesced_atomic_add_u32(next_count_ptr, 1u);
#else
        uint32_t base = atomicAdd(next_count_ptr, 1);
#endif
        return put(base, make_arg_pack(new_args...));
    }

    /**
     * @brief Spawn N children into the next frontier with identical args.
     * Each child gets a global tid from its buffer position. Returns false if
     * any could not be stored.
     */
    template<uint32_t M, typename... NewArgs>
    __device__ bool spawn(DIMS<M> dims, NewArgs... new_args) {
        uint32_t n = dims.get_size();
#ifdef ANDES_WARP_AGG_APPEND
        uint32_t base = andes::warp_reserve_any_u32(next_count_ptr, n);
#else
        uint32_t base = atomicAdd(next_count_ptr, n);
#endif
        const auto pack = make_arg_pack(new_args...);
        if (n == 0) { frontier_detail::release_spans(pack); return true; }
        frontier_detail::retain_spans(pack, (int)n - 1);   // one owned_span reference per child
        bool ok = true;
        for (uint32_t i = 0; i < n; i++) ok &= put((uint64_t)base + i, pack);
        return ok;
    }
};

/**
 * @brief Context of a frontier with .saturate (block size 1): automatic fold.
 *
 * Once the round is saturated (FrontierContext::saturated()), a single-entry
 * ctx.spawn(args...) does not write the child to the next buffer: it pushes it
 * on a small per-thread stack (ANDES_FOLD_STACK_BYTES), and the thread runs the
 * stacked entries (depth first) right after the spawning entry returns, before
 * its next round entry. A full stack sends the child to the next buffer as
 * usual. Each folded entry runs exactly as a spawned one would (its own
 * kill_task, continuation, owned_span release), only on this thread and in
 * this round. yield(), spawn(DIMS<M>) (children told apart by slot index) and
 * reserve()/write() never fold.
 *
 * A folded entry sees the round of the entry that spawned it: round(),
 * frontier_width(), saturated() and get_task_id() (the spawning round entry's
 * index) are those of that entry. A stop drops the pending folded entries.
 */
template<uint32_t BlockSize, typename ArgPackType, typename Fn, typename TaskPathType,
         typename ExecutorType, size_t ContinuationIndex, typename InitialArgsTuple>
struct FrontierFoldContext : FrontierContext<BlockSize, ArgPackType> {
    using Base = FrontierContext<BlockSize, ArgPackType>;
    static constexpr uint32_t K = [] {
        constexpr size_t n = (size_t)ANDES_FOLD_STACK_BYTES / sizeof(ArgPackType);
        return (uint32_t)(n < 1 ? 1 : (n > 64 ? 64 : n));
    }();

    Fn* fn_ = nullptr;
    bool fold_now_ = false;    // this round is saturated: spawn() folds
    uint32_t sp_ = 0;
    alignas(ArgPackType) unsigned char stk_[K * sizeof(ArgPackType)];

    __device__ explicit FrontierFoldContext(const Base& b) : Base(b) {}

    __device__ ArgPackType* slot(uint32_t i) { return reinterpret_cast<ArgPackType*>(stk_) + i; }

    // Continuation of a folded entry that was not killed, as frontier_kernel
    // does for a round entry.
    template<typename R>
    __device__ void emit(const R& result) {
        if constexpr (ContinuationIndex < TaskPathType::task_count) {
            auto* tp = reinterpret_cast<TaskPathType*>(this->control->task_path);
            auto* exec = reinterpret_cast<ExecutorType*>(this->control->executor);
            auto result_pack = make_arg_pack(result);
            auto* next_task = tp->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                result_pack,
                reinterpret_cast<ReducerMetadataBase*>(this->control->reducer_ptr),
                this->control->future_ptr,
                this->control->carry_ptr,
                reinterpret_cast<ReducerMetadataBase*>(this->control->parent_reducer_ptr),
                false);
            if (next_task != nullptr) exec->submit(next_task, this->control->launch_round);
        }
    }

    // Run the stacked entries (after a round entry returned).
    __device__ void drain() {
        while (sp_ > 0) {
            if (this->stop_requested()) {
                stop_detail::note_skipped(this->control->stop, sp_);
                for (uint32_t i = 0; i < sp_; ++i) {
                    frontier_detail::release_spans(*slot(i));
                    slot(i)->~ArgPackType();
                }
                sp_ = 0;
                return;
            }
            ArgPackType e = *slot(--sp_);
            slot(sp_)->~ArgPackType();
            this->filter_passed = true;
            auto result = e.apply_with_context(*fn_, *this);
            if constexpr (frontier_detail::pack_spans<ArgPackType>::value) frontier_detail::release_spans(e);
            if (this->filter_passed) emit(result);
        }
    }

    template<typename... NewArgs>
    __device__ bool spawn(NewArgs... new_args) {
        if (fold_now_ && sp_ < K) {
            new (slot(sp_++)) ArgPackType(make_arg_pack(new_args...));
            return true;
        }
        return Base::spawn(new_args...);
    }
    template<uint32_t M, typename... NewArgs>
    __device__ bool spawn(DIMS<M> dims, NewArgs... new_args) { return Base::spawn(dims, new_args...); }
};

// Forward declaration for mutual recursion
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_kernel(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control,
    uint32_t n_entries,
    uint32_t round_info,  // rounds completed before this one | (release-only round << 31)
    uint32_t first_entry  // first entry of this launch (non-zero only when a paused round resumes)
);

/**
 * @brief Controller kernel — runs after all frontier work threads complete.
 * Swaps buffers and relaunches, or creates continuation and frees resources.
 */
// Rounds whose grid has at most this many blocks run the controller step in
// the last block to finish (one ticket atomic per block), saving the dependent
// hop through the separate one-thread controller kernel. Larger grids keep the
// controller kernel: a per-block same-address ticket grows with the grid.
#ifndef ANDES_FRONTIER_INLINE_CTRL_MAX_BLOCKS
#define ANDES_FRONTIER_INLINE_CTRL_MAX_BLOCKS 1024u
#endif

// One controller step (one thread): swap buffers and tail-launch the next
// round, or drain and free. Runs in frontier_controller; the work kernel only
// carries the minimal steady-state relaunch (frontier_fast_relaunch) -- the
// full step inlined there inflated its registers (80 -> 222 on karatsuba).
// Controller, paused round: resume it (returns true) or, when no unit was
// skipped / the flow stopped, let the normal step finish it (false).
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ __noinline__ bool frontier_resume_paused(const Lambda& func, FrontierControlBlock<ArgPackType>* control) {
        const unsigned long long tk = control->ticket;
        const uint32_t skipped = (tk & FRONTIER_PAUSE_BIT) ? control->resume_ticket : 0xFFFFFFFFu;
        if (tk != 0ull) control->ticket = 0ull;
        if (skipped != 0xFFFFFFFFu) control->resume_ticket = 0xFFFFFFFFu;
        if ((tk & FRONTIER_PAUSE_BIT) && skipped != 0xFFFFFFFFu) {
            uint32_t tpb = ExecBlockSize / BlockSize;
            if (tpb == 0) tpb = 1;
            const uint64_t upb = (BlockSize == 1) ? (uint64_t)tpb * Grain : (uint64_t)tpb;   // entries per block
            const uint64_t upt = upb;                                                            // entries per ticket (a block)
            const uint64_t resume_at = (uint64_t)control->resume_base + (uint64_t)skipped * upt;
            const uint32_t n_cur = control->cur_n;
            const uint32_t nb = control->active ^ 1;
            if (resume_at < n_cur && !control->release_only && !stop_detail::is_stopped(control->stop)) {
                const uint32_t stored = frontier_detail::append_spill(control, nb, n_cur - (uint32_t)resume_at);
                control->counts[nb] = stored;
                control->resume_base = (uint32_t)resume_at;
                atomicAdd(&frontier_resumes_total<0>, 1ull);
                const uint64_t remaining = n_cur - resume_at;
                frontier_kernel<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                                TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                    <<<(uint32_t)((remaining + upb - 1) / upb), ExecBlockSize, control->smem_bytes,
                       cudaStreamTailLaunch>>>(func, control, n_cur, control->cur_round_info, (uint32_t)resume_at);
                return true;
            }
            if (resume_at < n_cur && stop_detail::is_stopped(control->stop))
                stop_detail::note_skipped(control->stop, n_cur - resume_at);   // stopped: the rest is skipped
        }
    return false;
}

template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_controller_slow(Lambda func, FrontierControlBlock<ArgPackType>* control);

template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple, bool Slow = false>
__device__ void frontier_control_step(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control
) {
    if constexpr (!Slow) {
        // A round that paused or spilled (rare) is finished by the slow
        // controller, a kernel of its own, so this step -- one thread on the
        // critical path between every two rounds -- stays exactly as lean as
        // before (extra code here measurably slowed many-round frontiers).
        const unsigned long long tk = control->ticket;
        if ((tk & FRONTIER_PAUSE_BIT) || control->spill_n != 0u) {
            frontier_controller_slow<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                                     TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                <<<1, 1, 0, cudaStreamTailLaunch>>>(func, control);
            return;
        }
        if (tk != 0ull) control->ticket = 0ull;   // a wide round's ticket count
    } else {
        // Paused round (a store spilled; see FrontierControlBlock::ticket):
        // grow the next buffer, append the spill to it and resume the SAME
        // round from the first unit that skipped.
        if (control->ticket != 0ull) {
            if (frontier_resume_paused<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                                       TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(func, control))
                return;
        }
    }
    // Load everything first (independent loads overlap; this is one thread on
    // the critical path between every two rounds), then decide, then store.
    const uint32_t active = control->active;
    const uint32_t next_idx = active ^ 1;
    uint32_t next_n = control->counts[next_idx];
    const uint32_t lim = control->limit[next_idx];
    const uint32_t cap = control->capacity;
    const uint32_t release_only = control->release_only;
    stop_state* const stop = control->stop;
    uint32_t grew = control->grew;
    const uint32_t round_done = control->round + 1;
    const bool carved = control->segs[active][1] != nullptr;

    // Reset the buffer we just consumed. Its grown segments stay allocated for
    // reuse; a failed segment is cleared so the next growth retries.
    control->counts[active] = 0;
    control->limit[active] = 0xFFFFFFFFu;
    if (carved)
        for (uint32_t k = 1; k < FRONTIER_MAX_SEGS && control->segs[active][k] != nullptr; ++k)   // carved in order
            if (control->segs[active][k] == frontier_detail::seg_failed<ArgPackType>()) control->segs[active][k] = nullptr;

    // Spilled entries (stores past the limit; see spill_store): every reserved
    // slot past the limit spilled, so the round's real entries are the stored
    // prefix plus the spill, which is appended to it below. Nothing is dropped.
    bool spilled = false;
    if constexpr (Slow) {
        if (control->spill_n != 0u) {
            next_n = frontier_detail::finish_spill(control, next_idx, next_n > lim ? lim : next_n,
                                                   release_only != 0u || stop_detail::is_stopped(stop));
            spilled = true;
        }
    }
    // Clamp the next round to the slots that are actually held (only reserved,
    // never written slots can remain past the limit now).
    if (!spilled && next_n > lim) {
        const unsigned long long lost = (unsigned long long)(next_n - lim);
        atomicAdd(&frontier_dropped_total<0>, lost);
#if defined(ANDES_DEBUG) || defined(ANDES_STATS)
        printf("andes frontier: %llu entries dropped in round %u (the next buffer could not grow past %u entries)\n",
               lost, control->round + 1, lim);
#endif
        andes_assert(false, "frontier dropped ", (unsigned)lost, " entries: growth allocation failed\n");
        next_n = lim;
    }
    control->round = round_done;
    // A stopped flow drains: no further rounds. (Entries holding owned_spans
    // get one release-only round so their references are returned.)
    bool release_next = false;
    if (release_only) next_n = 0;
    else if (next_n > 0 && stop_detail::is_stopped(stop)) {
        stop_detail::note_skipped(stop, next_n);
        if constexpr (frontier_detail::pack_spans<ArgPackType>::value || frontier_detail::pack_is_coro<ArgPackType>::value) {
            release_next = true; control->release_only = 1u;      // one drain round, then stop
        }
        else next_n = 0;
    }
    // Growth headroom for the round about to run (it writes into the buffer just
    // consumed, `active`) -- only once a round has actually outgrown the primary
    // capacity, so frontiers whose capacity is an upper bound never allocate.
    // (The first round that outgrows it pauses and spills instead; see above.)
    if (next_n > cap && !grew) { grew = 1u; control->grew = 1u; frontier_warn::note_grew(); }
    if (grew && next_n > 0 && !release_next)
        control->ensure_growth(active, (unsigned long long)next_n * ANDES_FRONTIER_GROWTH_FACTOR);
    if (next_n > 0) {
        // Swap and relaunch
        control->active = next_idx;
        uint32_t tpb = ExecBlockSize / BlockSize;
        if (tpb == 0) tpb = 1;
        // Each thread handles Grain contiguous entries, so a block covers
        // tpb*Grain entries — launch that many fewer blocks (board batching).
        uint64_t units_per_block = (BlockSize == 1) ? (uint64_t)tpb * Grain : (uint64_t)tpb;   // grain applies to block size 1; one pass per block (pause / resume)
        uint64_t blocks_needed = ((uint64_t)next_n + units_per_block - 1) / units_per_block;
        uint32_t n_blocks = (uint32_t)blocks_needed;

        frontier_kernel<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                        TaskPathType, ExecutorType, ContinuationIndex,
                        InitialArgsTuple>
            <<<n_blocks, ExecBlockSize, control->smem_bytes,
               cudaStreamTailLaunch>>>(func, control, next_n,
                                       (round_done & 0x7FFFFFFFu) | (release_next ? 0x80000000u : 0u), 0u);
    } else {
        // Frontier drained — per-entry continuations already submitted during execution.
        // Just handle parent reducer decrement and cleanup.
        if (control->parent_reducer_ptr != nullptr) {
            atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                control->parent_reducer_ptr)->pending_defers, 1);
        }
        if (control->spill != nullptr) control->free_spill();

        // Free buffers, growth pools (every grown segment lives in one) and the control block
        for (uint32_t b = 0; b < 2; ++b) andes::global_free(control->buffers[b]);
        for (uint32_t i = 0; i < control->n_pools; ++i) andes::global_free(control->pools[i]);
        andes::global_free(control);
    }
}

template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_controller(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control
) {
    ANDES_FPROF_SPAN(C_CTRL);   // profiled as framework (controller), not frontier work
    frontier_control_step<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                          TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(func, control);
}

// Controller for a round that paused or spilled (see frontier_control_step).
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_controller_slow(Lambda func, FrontierControlBlock<ArgPackType>* control) {
    ANDES_FPROF_SPAN(C_CTRL);
    frontier_control_step<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                          TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple, true>(func, control);
}

// Tail-launch the next frontier round from the work kernel's last block. Out of
// line: building the launch parameter buffer (incl. the functor) inline grew
// the work kernel's registers (80 -> 222 on karatsuba_frontier).
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ __noinline__ void frontier_relaunch(
    const Lambda& func, FrontierControlBlock<ArgPackType>* control, uint32_t next_n, uint32_t round_info
) {
    uint32_t tpb = ExecBlockSize / BlockSize;
    if (tpb == 0) tpb = 1;
    const uint64_t units_per_block = (BlockSize == 1) ? (uint64_t)tpb * Grain : (uint64_t)tpb;   // grain applies to block size 1; one pass per block (pause / resume)
    frontier_kernel<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                    TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
        <<<(uint32_t)(((uint64_t)next_n + units_per_block - 1) / units_per_block),
           ExecBlockSize, control->smem_bytes, cudaStreamTailLaunch>>>(func, control, next_n, round_info, 0u);
}

/**
 * @brief Double-buffered frontier kernel.
 * Runs functor for each entry in current buffer. Threads spawn children
 * into the next buffer via ctx.spawn(). Tail-launches controller.
 */
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_kernel(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control,
    uint32_t n_entries,
    uint32_t round_info,  // rounds completed before this one | (release-only round << 31)
    uint32_t first_entry  // first entry of this launch (non-zero only when a paused round resumes)
) {
    ANDES_FPROF_SPAN(C_FRONT);
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);

    uint32_t active = control->active;
    const uint32_t next_b = active ^ 1;

    constexpr uint32_t bs = BlockSize;

    const uint32_t cap = control->capacity;
    ArgPackType* const cur_primary = control->buffers[active];
    // A frontier with .saturate runs with the folding context (fold_fn functor).
    constexpr bool kFold = frontier_detail::is_fold_fn<Lambda>::value;
    using Fn = typename frontier_detail::fold_inner<Lambda>::type;
    using BaseCtx = FrontierContext<BlockSize, ArgPackType>;
    using CtxT = std::conditional_t<kFold,
        FrontierFoldContext<BlockSize, ArgPackType, Fn, TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>,
        BaseCtx>;
    // (No reference to the functor parameter is formed on the plain path: it
    // would move the parameter into local memory, which costs every round.)
    CtxT ctx{BaseCtx{allocator, 0, 0, true,
                     control, next_b, &control->counts[next_b], control->buffers[next_b], cap}};
    auto entry = [&](uint64_t i) -> ArgPackType& { return i < cap ? cur_primary[i] : control->at_grown(active, i); };
    // After a stop, the controller runs one release-only round for entries that
    // hold owned_spans (stop checks themselves happen in the controller, at round
    // boundaries, so the hot kernel carries no stop-poll code).
    if (round_info >> 31) {
        // Coroutine entries run normally in the drain round (they see the stop);
        // other entries holding owned_spans only give their references back.
        if constexpr (frontier_detail::pack_spans<ArgPackType>::value && !frontier_detail::pack_is_coro<ArgPackType>::value) {
            const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
            for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n_entries; i += stride)
                frontier_detail::release_spans(entry(i));
        }
        if constexpr (!frontier_detail::pack_is_coro<ArgPackType>::value) n_entries = 0;
    }

    // Seed the undersaturation signal: this round's width (n_entries) vs ~one
    // GPU wave of tasks (control->wave, computed at launch). saturate comes from
    // the operator's .saturate<W>() config. See FrontierContext::undersaturated().
    {
        ctx.frontier_width_ = n_entries;
        ctx.wave            = control->wave;
        ctx.saturate        = control->saturate;
        ctx.round_          = round_info & 0x7FFFFFFFu;
    }
    if constexpr (kFold) {
        ctx.fn_ = &func.f;
        ctx.fold_now_ = ctx.saturated();
    }

    // Claim this block's range of entries with the round's ticket. A round
    // that spilled is paused: blocks claiming after that skip their range,
    // which the controller resumes (see FrontierControlBlock::ticket).
    // Grids of at most ANDES_FRONTIER_PAUSE_MIN_BLOCKS blocks are not paused
    // (their blocks all start right away, so a pause would skip nothing): they
    // keep the plain blockIdx mapping and pay nothing.
    // One ticket per block (per-warp tickets cost SSSP 2%: 8x the atomics on
    // one address in its wide rounds).
    uint64_t vblock = blockIdx.x;
    if (gridDim.x > ANDES_FRONTIER_PAUSE_MIN_BLOCKS) {
        __shared__ unsigned long long s_frontier_ticket;
        if (threadIdx.x == 0) s_frontier_ticket = atomicAdd(&control->ticket, 1ull);
        __syncthreads();
        const unsigned long long t = s_frontier_ticket;
        const uint64_t unit = (t & 0xFFFFFFFFull);
        vblock = unit;
        if (t & FRONTIER_PAUSE_BIT) {
            if (threadIdx.x == 0) {
                atomicMin(&control->resume_ticket, (uint32_t)unit);
                // What the controller needs to resume this launch (same values from every skipped unit).
                control->cur_n = n_entries;
                control->cur_round_info = round_info;
                control->resume_base = first_entry;
            }
            n_entries = 0;   // skip: resumed later
        }
    }
    uint64_t global_tid = vblock * (uint64_t)blockDim.x + threadIdx.x;
    if constexpr (bs == 1) {
        // Board batching: each thread processes Grain contiguous entries. The
        // controller launches Grain× fewer blocks, so per-entry dispatch is
        // amortized (matches the GRAIN coarsening of a hand-rolled wavefront).
        // Grain==1 reduces to one entry per thread.
        uint64_t start = first_entry + global_tid * (uint64_t)Grain;
        for (uint32_t g = 0; g < Grain; g++) {
            uint64_t idx = start + g;
            if (idx >= n_entries) break;
            ctx.my_tid = idx;
            ctx.filter_passed = true;   // reset per entry (kill_task clears it)
            auto result = [&]() {
                if constexpr (kFold) return entry(idx).apply_with_context(func.f, ctx);
                else return entry(idx).apply_with_context(func, ctx);
            }();
            if constexpr (frontier_detail::pack_spans<ArgPackType>::value)
                frontier_detail::release_spans(entry(idx));   // the entry is consumed

            // If not killed, create continuation task for next flow stage
            if constexpr (ContinuationIndex < TaskPathType::task_count) {
                if (ctx.filter_passed) {
                    auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
                    auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
                    auto result_pack = make_arg_pack(result);
                    auto* next_task = tp->template createNextTask<
                        ContinuationIndex, InitialArgsTuple>(
                        result_pack,
                        reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                        control->future_ptr,
                        control->carry_ptr,
                        reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr),
                        false);
                    if (next_task != nullptr) {
                        exec->submit(next_task, control->launch_round);
                    }
                }
            }
            // Folding frontier: run the children this entry folded.
            if constexpr (kFold) ctx.drain();
        }
    } else {
        uint32_t tasks_per_block = blockDim.x / bs;
        uint32_t local_task = threadIdx.x / bs;
        uint32_t block_rank = threadIdx.x % bs;
        ctx.block_id = block_rank;

        for (uint64_t base = first_entry + vblock * tasks_per_block;
             base < n_entries;
             base += gridDim.x * tasks_per_block) {

            uint64_t lt = base + local_task;
            if (lt < n_entries && local_task < tasks_per_block) {
                ctx.my_tid = lt;
                ctx.filter_passed = true;
                auto result = entry(lt).apply_with_context(func, ctx);   // block<N>: never a fold

                // Only block_rank 0 creates continuation
                if constexpr (ContinuationIndex < TaskPathType::task_count) {
                    if (ctx.filter_passed && block_rank == 0) {
                        auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
                        auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
                        auto result_pack = make_arg_pack(result);
                        auto* next_task = tp->template createNextTask<
                            ContinuationIndex, InitialArgsTuple>(
                            result_pack,
                            reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                            control->future_ptr,
                            control->carry_ptr,
                            reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr),
                            false);
                        if (next_task != nullptr) {
                            exec->submit(next_task, control->launch_round);
                        }
                    }
                }
            }

            __syncthreads();
            if (threadIdx.x == 0) allocator.reset();
            if constexpr (frontier_detail::pack_spans<ArgPackType>::value) {
                // The whole team is done with the entry: its rank 0 gives the references back.
                if (lt < n_entries && local_task < tasks_per_block && block_rank == 0)
                    frontier_detail::release_spans(entry(lt));
            }
            __syncthreads();
        }
    }

    if (gridDim.x <= ANDES_FRONTIER_INLINE_CTRL_MAX_BLOCKS) {
        // Small grid: the last block to finish runs the controller step itself
        // (its tail launch of the next round still starts after this grid).
        // Every thread fences its spawns before the block's ticket.
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint32_t ticket = atomicAdd(&control->blocks_done, 1u);
            if (ticket == gridDim.x - 1) {
                __threadfence();             // see every block's spawns / counts
                control->blocks_done = 0u;
                // Steady state (next round fits the held buffer, no growth, no
                // carved segments, not stopped / draining): swap and relaunch
                // here. Anything else goes through the controller kernel.
                const uint32_t next_n = control->counts[next_b];
                const bool fast = next_n > 0 && next_n <= cap && !control->grew &&
                                  next_n <= control->limit[next_b] &&
                                  !control->release_only && control->segs[active][1] == nullptr &&
                                  !stop_detail::is_stopped(control->stop);
                if (fast) {
                    control->counts[active] = 0;
                    control->limit[active] = 0xFFFFFFFFu;
                    const uint32_t round_done = control->round + 1;
                    control->round = round_done;
                    control->active = next_b;
                    frontier_relaunch<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                                      TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
                        func, control, next_n, round_done & 0x7FFFFFFFu);
                } else {
                    frontier_controller<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                                        TaskPathType, ExecutorType, ContinuationIndex,
                                        InitialArgsTuple>
                        <<<1, 1, 0, cudaStreamTailLaunch>>>(func, control);
                }
            }
        }
    } else if (threadIdx.x == 0 && blockIdx.x == 0) {
        // Large grid: tail-launch the controller after ALL blocks complete
        frontier_controller<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                            TaskPathType, ExecutorType, ContinuationIndex,
                            InitialArgsTuple>
            <<<1, 1, 0, cudaStreamTailLaunch>>>(func, control);
    }
}

/**
 * @brief Launch a frontier chain from device code (called from execute_chain).
 *
 * Allocates control block + double buffers via Gallatin, seeds initial
 * frontier, and fire-and-forget launches the first frontier kernel.
 */
template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename CapacityFunctor, uint32_t BlockSize,
         uint32_t Saturate, uint32_t Grain,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_frontier(
    Lambda func,
    CapacityFunctor capacity_func,
    TaskPathType* task_path,
    ExecutorType* executor,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    uint32_t smem_bytes,
    uint32_t launch_round = 0
) {
    using AP = ArgPack<Args...>;
    using FCB = FrontierControlBlock<AP>;

    // Call capacity functor to determine buffer size
    uint32_t capacity = initial_args.apply(capacity_func);

    // Allocate control block and buffers
    if (capacity == 0) capacity = 1;   // the seed needs one slot; the buffers grow from there
    auto* control = (FCB*)andes::global_malloc(sizeof(FCB));
    andes_assert(control != nullptr, "frontier: control block allocation failed\n");
    control->buffers[0] = (AP*)andes::global_malloc(capacity * sizeof(AP));
    control->buffers[1] = (AP*)andes::global_malloc(capacity * sizeof(AP));
    andes_assert(control->buffers[0] != nullptr && control->buffers[1] != nullptr,
                 "frontier: buffer allocation failed (capacity ", capacity, ")\n");
    for (uint32_t b = 0; b < 2; ++b) {
        control->segs[b][0] = control->buffers[b];
        for (uint32_t k = 1; k < FRONTIER_MAX_SEGS; ++k) control->segs[b][k] = nullptr;
        control->limit[b] = 0xFFFFFFFFu;
    }
    control->counts[0] = 1;
    control->counts[1] = 0;
    control->capacity = capacity;
    control->active = 0;
    control->round = 0;
    control->release_only = 0;
    control->grew = 0;
    control->blocks_done = 0;
    control->spill = nullptr;
    control->spill_ready = 0;
    control->spill_cached = 0;
    control->spill_n = 0;
    control->acquire_spill_reserve();   // spill memory, outside the frontier kernel (cached across launches)
    control->ticket = 0ull;
    control->resume_ticket = 0xFFFFFFFFu;
    control->resume_base = 0u;
    control->cur_n = 1u;
    control->cur_round_info = 0u;
    control->launch_round = launch_round;
    control->stop = stop_detail::task_path_stop(task_path);
    control->n_pools = 0;
    control->pool = nullptr; control->pool_cap = 0; control->pool_used = 0;
    // Initial growth headroom for the seed round (it runs before any
    // controller), only for small capacity hints: a large capacity is taken as
    // an upper bound and allocates nothing extra.
    if (capacity < ANDES_FRONTIER_INITIAL_POOL_ENTRIES) control->ensure_growth(1, ANDES_FRONTIER_INITIAL_POOL_ENTRIES);
    control->task_path = task_path;
    control->executor = executor;
    control->reducer_ptr = reducer_ptr;
    control->future_ptr = future_ptr;
    control->carry_ptr = carry_ptr;
    control->parent_reducer_ptr = parent_reducer_ptr;
    control->smem_bytes = smem_bytes;
    control->max_blocks = executor->max_blocks();
    control->saturate = Saturate;
    {
        // ~one GPU wave of tasks = FULL occupancy (num_sms × maxThreadsPerSM),
        // divided by threads-per-task, NOT one block per SM. This is the auto
        // (.saturate()) knee: the frontier should coarsen to serial work only
        // once there is enough work to fill EVERY resident thread — one
        // block/SM (the old value) under-saturates the serial round ~(occupancy)×
        // and switches far too early (measured ~5× too small on n_queens).
        uint32_t threads_per_task = (BlockSize == 0) ? 1u : BlockSize;
        control->wave = (executor->num_sms * executor->max_threads_per_sm) / threads_per_task;
        if (control->wave == 0) control->wave = 1;
    }

    // Seed: single entry with initial args
    control->buffers[0][0] = initial_args;

    __threadfence();

    constexpr uint32_t ebs = ExecutorType::ExecutorBlockSize;
    uint32_t tpb = ebs / BlockSize;
    if (tpb == 0) tpb = 1;
    uint32_t n_blocks = 1;

    // .saturate on a single-thread, non-coroutine frontier: automatic fold
    // (FrontierFoldContext), selected by the fold_fn functor wrapper.
    constexpr bool fold = Saturate != 0u && BlockSize == 1u && !frontier_detail::pack_is_coro<AP>::value;
    if constexpr (fold) {
        using KL = frontier_detail::fold_fn<Lambda>;
        frontier_kernel<KL, BlockSize, AP, ebs, Grain,
                        TaskPathType, ExecutorType,
                        ContinuationIndex, InitialArgsTuple>
            <<<n_blocks, ebs, smem_bytes, cudaStreamFireAndForget>>>(
                KL{func}, control, 1, 0u, 0u);
    } else {
    frontier_kernel<Lambda, BlockSize, AP, ebs, Grain,
                    TaskPathType, ExecutorType,
                    ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ebs, smem_bytes, cudaStreamFireAndForget>>>(
            func, control, 1, 0u, 0u);
    }
}

} // namespace andes

#endif // ANDES_FRONTIER_CUH
