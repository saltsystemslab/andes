// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_FLOW_PROFILE_CUH
#define ANDES_FLOW_PROFILE_CUH
// Flow timeline profiler — part of ANDES_STATS (also enabled by ANDES_ROUND_TRACE).
//
// Answers "where does a flow's wall time go?" in latency terms:
//   * GPU busy vs idle over each launch_tasks(): a sweep over begin/end
//     timestamps of sampled blocks (block 0, every 32nd, the last 32) of every
//     executor kernel. "Useful" kernels are the ones that run user work
//     (process_*, typed_*, dispatch_large, wave, frontier); everything else
//     (controller, cleanup, holder/free drains) is framework.
//   * Every idle gap is labeled by the useful kernel class that ended before it,
//     the one that started after it, and the framework activity inside it
//     (controller round, cleanup chain, holder-queue drain, free-queue drain).
//   * Executor rounds (incl. drain-only rounds), defer() call sites, and malloc
//     call sites on single-task (critical-path) rounds with their latency.
//   * Host submit()/launch_tasks() wall time not covered by device time.
// A compact block is printed after every launch (silence with ANDES_STATS_QUIET=1),
// a cumulative report at exit, and raw events go to $ANDES_STATS_CSV if set.
// Device cost: a few atomics + ring writes per sampled block; measured traced
// device time within a few % of untraced on the registered suite (d4067).
#if defined(ANDES_STATS) || defined(ANDES_ROUND_TRACE)
#define ANDES_FLOW_PROFILE 1
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <map>
#include <string>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

namespace andes { namespace fprof {

struct Ev { unsigned long long t; uint32_t code; uint32_t round; uint32_t aux; uint32_t aux2; };
static constexpr uint32_t CAP = 1u << 20;     // timeline events per launch
static constexpr uint32_t RMAX = 1u << 15;    // rounds tracked per launch
static constexpr uint32_t NCLS = 11;
static constexpr uint32_t NSITE = 128;
enum : uint32_t { C_CTRL = 0, C_PROC, C_TYPED, C_DISP, C_CLEAN, C_RESET, C_HDRAIN, C_FDRAIN, C_WAVE, C_FRONT, C_OTHER };
enum : uint32_t { CTRL_BEG = 1, CTRL_END = 2, KBEG = 30, KEND = 31, SUB_BEG = 40, SUB_END = 41, CTRL_PH = 50 };
// Controller phases (CTRL_PH aux = phase<<8 | queue_id, aux2 = item count):
enum : uint32_t { PH_DISPATCH_BEG = 1, PH_DISPATCH_END = 2, PH_CLEAN_BEG = 3, PH_CLEAN_END = 4,
                  PH_FREE_BEG = 5, PH_FREE_END = 6, PH_SYNC = 7, PH_RELAUNCH_BEG = 8, PH_RELAUNCH_END = 9 };
enum : uint32_t { K_TYPED_LAUNCH = 0, K_INLINE_LAUNCH, K_DIRECT_SUBMIT, K_DEFER, K_NCOUNT };
inline const char* cls_name(uint32_t c) {
    static const char* n[] = {"ctrl", "process", "typed", "dispatch", "clean", "reset", "hdrain", "fdrain", "wave", "frontier", "other"};
    return c < NCLS ? n[c] : "?";
}
struct Site { unsigned int key; unsigned int line; unsigned long long count; unsigned long long ns; char name[40]; };

static __device__ Ev evs[CAP];
static __device__ unsigned int n_ev;
static __device__ unsigned long long r_tasks[RMAX];
static __device__ unsigned long long r_mal_ns[RMAX], r_mal_n[RMAX], r_free_ns[RMAX], r_free_n[RMAX];
static __device__ unsigned long long counters[K_NCOUNT];
// True per-round end times: EVERY block's thread 0 records its exit (the sampled
// timeline alone can miss straggler blocks of an imbalanced grid).
static __device__ unsigned long long r_work_end[RMAX], r_any_end[RMAX];
static __device__ Site defer_sites[NSITE], malloc_sites[NSITE];
static __device__ uint32_t cur_round = 0xFFFFFFFFu;   // set by the controller each round; closed outside launch_tasks
static __device__ unsigned int max_round;
static __device__ uint32_t submit_active;            // inside submit_with_future_kernel (before launch_tasks)
static __device__ unsigned long long sub_mal_ns, sub_mal_n;

// ANDES_STATS_TASKTIME (diagnostic; implies ANDES_STATS_EXACT_END): per-round
// duration statistics of every task run(), allocator call and queue add_task,
// to tell user-code imbalance from allocator / enqueue contention.
#if defined(ANDES_STATS_TASKTIME) && !defined(ANDES_STATS_EXACT_END)
#define ANDES_STATS_EXACT_END 1
#endif
enum : uint32_t { TT_RUN = 0, TT_MALLOC, TT_FREE, TT_ADD, TT_ADDSLOW, TT_NK };
static constexpr uint32_t TT_RMAX = 1024, TT_NB = 16;   // histogram bucket b: [2^b, 2^(b+1)) x 256 ns
#ifdef ANDES_STATS_TASKTIME
static __device__ unsigned long long tt_ns[TT_NK][TT_RMAX], tt_n[TT_NK][TT_RMAX], tt_max[TT_NK][TT_RMAX], tt_hist[TT_NK][TT_RMAX][TT_NB];
#endif

__device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t rr() { return *(volatile uint32_t*)&cur_round; }
__device__ __forceinline__ bool in_launch() { return rr() != 0xFFFFFFFFu; }
__device__ __forceinline__ bool single_round() {      // <=1 task dispatched this round (critical-path chain)
    return in_launch() && *(volatile unsigned long long*)&r_tasks[rr() % RMAX] <= 1ULL;
}
__device__ __forceinline__ bool in_submit() { return *(volatile uint32_t*)&submit_active != 0u; }
__device__ __forceinline__ void ev(uint32_t code, uint32_t round, uint32_t aux, uint32_t aux2, unsigned long long t) {
    unsigned int i = atomicAdd(&n_ev, 1u);
    if (i < CAP) { evs[i].t = t; evs[i].code = code; evs[i].round = round; evs[i].aux = aux; evs[i].aux2 = aux2; }
}
#ifdef ANDES_STATS_TASKTIME
__device__ __forceinline__ void tt_add(uint32_t k, unsigned long long dt) {
    uint32_t r = rr(); if (r == 0xFFFFFFFFu) return; r %= TT_RMAX;
    atomicAdd(&tt_ns[k][r], dt); atomicAdd(&tt_n[k][r], 1ULL); atomicMax(&tt_max[k][r], dt);
    unsigned long long q = dt >> 8; uint32_t b = 0; while (q > 1 && b + 1 < TT_NB) { q >>= 1; ++b; }
    atomicAdd(&tt_hist[k][r][b], 1ULL);
}
struct TTScope { uint32_t k; unsigned long long t0; __device__ TTScope(uint32_t kk) : k(kk), t0(now()) {} __device__ ~TTScope() { tt_add(k, now() - t0); } };
#endif
__device__ __forceinline__ void count(uint32_t k) { if (in_launch()) atomicAdd(&counters[k], 1ULL); }
__device__ __forceinline__ void site_add(Site* tab, const char* file, int line, unsigned long long ns) {
    const char* b = file; for (const char* p = file; *p; ++p) if (*p == '/') b = p + 1;
    unsigned int h = 2166136261u; for (const char* p = b; *p; ++p) h = (h ^ (uint8_t)*p) * 16777619u;
    unsigned int key = (h * 31u + (unsigned)line) | 1u;
    for (unsigned int i = 0, s = key % NSITE; i < NSITE; ++i, s = (s + 1) % NSITE) {
        unsigned int cur = atomicCAS(&tab[s].key, 0u, key);
        if (cur == 0u) {   // claimed: fill the name/line once
            tab[s].line = (unsigned)line; int j = 0; for (; b[j] && j < 39; ++j) tab[s].name[j] = b[j]; tab[s].name[j] = 0;
        }
        if (cur == 0u || cur == key) { atomicAdd(&tab[s].count, 1ULL); atomicAdd(&tab[s].ns, ns); return; }
    }
}
// Kernel span: sampled blocks record begin/end into the timeline.
struct Span {
    uint32_t cls, r; bool on;
    __device__ Span(uint32_t c) : cls(c), r(rr()),
        on(r != 0xFFFFFFFFu && threadIdx.x == 0 && ((blockIdx.x & 31u) == 0 || blockIdx.x + 32 >= gridDim.x)) {
        if (on) ev(KBEG, r, cls, blockIdx.x, now());
    }
    __device__ ~Span() {
#ifdef ANDES_STATS_EXACT_END
        // Diagnostic mode: every thread records its exit, so intra-block
        // stragglers (long-running warps after thread 0 is done) are counted.
        if (r != 0xFFFFFFFFu && threadIdx.x != 0) {
            unsigned long long t = now();
            atomicMax(&r_any_end[r % RMAX], t);
            if (cls == C_PROC || cls == C_TYPED || cls == C_DISP || cls == C_WAVE || cls == C_FRONT) atomicMax(&r_work_end[r % RMAX], t);
        }
#endif
        if (r != 0xFFFFFFFFu && threadIdx.x == 0) {
            unsigned long long t = now();
            atomicMax(&r_any_end[r % RMAX], t);
            if (cls == C_PROC || cls == C_TYPED || cls == C_DISP || cls == C_WAVE || cls == C_FRONT) atomicMax(&r_work_end[r % RMAX], t);
            if (on) ev(KEND, r, cls, blockIdx.x, t);
        }
    }
};

// Submit kernel span (runs before launch_tasks; seeds the flow, often running
// Group 0 inline). Thread 0's exit approximates the kernel end.
struct SubmitSpan {
    bool on;
    __device__ SubmitSpan() : on(threadIdx.x == 0 && blockIdx.x == 0) { if (on) { submit_active = 1u; ev(SUB_BEG, 0xFFFFFFFEu, 0, 0, now()); } }
    __device__ ~SubmitSpan() { if (on) { ev(SUB_END, 0xFFFFFFFEu, 0, 0, now()); submit_active = 0u; } }
};

// ------------------------------- host side --------------------------------
struct GapAgg { double us = 0; unsigned long long n = 0; };
struct SiteAgg { std::string name; unsigned line = 0; unsigned long long count = 0; double us = 0; };
struct Agg {
    unsigned long long launches = 0, submits = 0, rounds = 0, drain_rounds = 0, single_rounds = 0, ring_overflow = 0;
    double span_us = 0, busy_us = 0, drain_round_us = 0, host_launch_us = 0, host_submit_us = 0;
    double mal1_us = 0, free1_us = 0; unsigned long long mal1_n = 0, free1_n = 0;
    double sub_us = 0, sub_gap_us = 0, sub_mal_us = 0, outside_us = 0; unsigned long long sub_n = 0, sub_mal_cnt = 0;
    unsigned long long cls_launch[NCLS] = {};
    unsigned long long counters[K_NCOUNT] = {};
    std::map<std::string, GapAgg> gaps;
    std::map<unsigned, SiteAgg> defer_sites, malloc_sites;
};
// Heap-allocated and never destroyed: the exit report runs from atexit, after
// function-local statics constructed later than its registration are gone.
inline Agg& total() { static Agg* a = new Agg(); return *a; }
inline double& pending_submit_us() { static double* v = new double(0); return *v; }
inline unsigned& pending_submits() { static unsigned* v = new unsigned(0); return *v; }
inline bool quiet() { const char* q = getenv("ANDES_STATS_QUIET"); return q && *q && *q != '0'; }

inline void reset_device(uint32_t nr) {
    static std::vector<unsigned char> z((size_t)RMAX * 8, 0);
    if (nr > RMAX) nr = RMAX;
    cudaMemcpyToSymbol(r_tasks, z.data(), nr * 8); cudaMemcpyToSymbol(r_mal_ns, z.data(), nr * 8);
    cudaMemcpyToSymbol(r_mal_n, z.data(), nr * 8); cudaMemcpyToSymbol(r_free_ns, z.data(), nr * 8);
    cudaMemcpyToSymbol(r_free_n, z.data(), nr * 8);
    cudaMemcpyToSymbol(r_work_end, z.data(), nr * 8); cudaMemcpyToSymbol(r_any_end, z.data(), nr * 8);
    static std::vector<unsigned char> zs(sizeof(Site) * NSITE, 0);
    cudaMemcpyToSymbol(defer_sites, zs.data(), zs.size()); cudaMemcpyToSymbol(malloc_sites, zs.data(), zs.size());
    unsigned long long zc[K_NCOUNT] = {}; cudaMemcpyToSymbol(counters, zc, sizeof(zc));
    unsigned long long z0 = 0; cudaMemcpyToSymbol(sub_mal_ns, &z0, 8); cudaMemcpyToSymbol(sub_mal_n, &z0, 8);
    unsigned int u0 = 0; cudaMemcpyToSymbol(n_ev, &u0, 4); cudaMemcpyToSymbol(max_round, &u0, 4);
    uint32_t closed = 0xFFFFFFFFu; cudaMemcpyToSymbol(cur_round, &closed, 4);
#ifdef ANDES_STATS_TASKTIME
    { static std::vector<unsigned char> zt(sizeof(unsigned long long) * TT_NK * TT_RMAX * TT_NB, 0);
      cudaMemcpyToSymbol(tt_ns, zt.data(), 8 * TT_NK * TT_RMAX); cudaMemcpyToSymbol(tt_n, zt.data(), 8 * TT_NK * TT_RMAX);
      cudaMemcpyToSymbol(tt_max, zt.data(), 8 * TT_NK * TT_RMAX); cudaMemcpyToSymbol(tt_hist, zt.data(), zt.size()); }
#endif
}
inline void report();
inline void init_once() {
    static bool done = false;
    if (!done) { done = true; reset_device(RMAX); cudaDeviceSynchronize(); atexit([] { report(); }); }
}
inline void on_submit(double us) { pending_submit_us() += us; pending_submits()++; }
struct SubmitTimer {
    std::chrono::steady_clock::time_point t0;
    SubmitTimer() { init_once(); t0 = std::chrono::steady_clock::now(); }
    ~SubmitTimer() { on_submit(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
};

inline std::string gap_label(int a, int b, unsigned inside) {
    std::string s = std::string(a < 0 ? "start" : cls_name(a)) + " -> " + (b < 0 ? "end" : cls_name(b)) + "  [";
    const char* f[] = {"controller", "cleanup", "holder-drain", "free-drain"}; bool any = false;
    for (int i = 0; i < 4; ++i) if (inside & (1u << i)) { s += (any ? "+" : ""); s += f[i]; any = true; }
    return s + (any ? "]" : "launch latency]");
}

// Analyze the launch that just finished; accumulate; print a compact block.
inline void after_launch(double launch_us) {
    Agg L; L.launches = 1; L.host_launch_us = launch_us; L.host_submit_us = pending_submit_us(); L.submits = pending_submits();
    pending_submit_us() = 0; pending_submits() = 0;
    unsigned int nev = 0, mr = 0; cudaMemcpyFromSymbol(&nev, n_ev, 4); cudaMemcpyFromSymbol(&mr, max_round, 4);
    if (nev > CAP) { L.ring_overflow = 1; nev = CAP; }
    uint32_t nr = std::min<uint32_t>(mr + 1, RMAX);
    std::vector<Ev> e(nev); if (nev) cudaMemcpyFromSymbol(e.data(), evs, nev * sizeof(Ev));
    std::vector<unsigned long long> rt(nr), mn(nr), mc(nr), fn(nr), fc(nr), we(nr), ae(nr);
    cudaMemcpyFromSymbol(rt.data(), r_tasks, nr * 8); cudaMemcpyFromSymbol(mn.data(), r_mal_ns, nr * 8);
    cudaMemcpyFromSymbol(mc.data(), r_mal_n, nr * 8); cudaMemcpyFromSymbol(fn.data(), r_free_ns, nr * 8);
    cudaMemcpyFromSymbol(fc.data(), r_free_n, nr * 8);
    cudaMemcpyFromSymbol(we.data(), r_work_end, nr * 8); cudaMemcpyFromSymbol(ae.data(), r_any_end, nr * 8);
    std::vector<Site> ds(NSITE), ms(NSITE);
    cudaMemcpyFromSymbol(ds.data(), defer_sites, sizeof(Site) * NSITE); cudaMemcpyFromSymbol(ms.data(), malloc_sites, sizeof(Site) * NSITE);
    unsigned long long cnt[K_NCOUNT]; cudaMemcpyFromSymbol(cnt, counters, sizeof(cnt));
    for (int k = 0; k < (int)K_NCOUNT; ++k) L.counters[k] = cnt[k];
    { unsigned long long a = 0, b = 0; cudaMemcpyFromSymbol(&a, sub_mal_ns, 8); cudaMemcpyFromSymbol(&b, sub_mal_n, 8); L.sub_mal_us = a / 1e3; L.sub_mal_cnt = b; }
    for (auto& s : ds) if (s.key) { auto& a = L.defer_sites[s.key]; a.name = s.name; a.line = s.line; a.count += s.count; a.us += s.ns / 1e3; }
    for (auto& s : ms) if (s.key) { auto& a = L.malloc_sites[s.key]; a.name = s.name; a.line = s.line; a.count += s.count; a.us += s.ns / 1e3; }

    std::sort(e.begin(), e.end(), [](const Ev& a, const Ev& b) { return a.t < b.t; });
    std::vector<std::pair<unsigned long long, uint32_t>> cbeg;   // (t, round)
    unsigned long long t_end = 0;
    for (auto& x : e) {
        if (x.code == CTRL_BEG) cbeg.push_back({x.t, x.round});
        if (x.code == KEND || x.code == CTRL_END) t_end = std::max(t_end, x.t);
        if (x.code == KBEG && x.aux2 == 0) L.cls_launch[x.aux]++;
    }
    if (!cbeg.empty()) {
        unsigned long long t0 = cbeg.front().first, sb = 0, last_se = 0, first_sb = 0;
        for (auto& x : e) {
            if (x.code == SUB_BEG && x.t <= t0) { sb = x.t; if (!first_sb) first_sb = x.t; }
            if (x.code == SUB_END && x.t <= t0 && sb) { L.sub_us += (x.t - sb) / 1e3; L.sub_n++; last_se = x.t; sb = 0; }
        }
        if (last_se) L.sub_gap_us = (t0 - last_se) / 1e3;
        double dev_all = (t_end - (first_sb ? first_sb : t0)) / 1e3;
        L.outside_us = (L.host_launch_us + L.host_submit_us) - dev_all;
        L.span_us = (t_end - t0) / 1e3; L.rounds = cbeg.size();
        for (size_t k = 0; k < cbeg.size(); ++k) {
            uint32_t r = cbeg[k].second; unsigned long long tasks = r < nr ? rt[r] : 0;
            if (tasks <= 1 && r < nr) { L.single_rounds += (tasks == 1); L.mal1_us += mn[r] / 1e3; L.mal1_n += mc[r]; L.free1_us += fn[r] / 1e3; L.free1_n += fc[r]; }
            if (tasks == 0 && k + 1 < cbeg.size()) { L.drain_rounds++; L.drain_round_us += (cbeg[k + 1].first - cbeg[k].first) / 1e3; }
        }
        // busy/idle sweep over sampled blocks of useful kernels
        auto useful = [](uint32_t c) { return c == C_PROC || c == C_TYPED || c == C_DISP || c == C_WAVE || c == C_FRONT; };
        auto fwbit = [](uint32_t c) -> unsigned { return (c == C_CLEAN || c == C_RESET) ? 2u : c == C_HDRAIN ? 4u : c == C_FDRAIN ? 8u : 0u; };
        long active = 0; unsigned long long last_end = t0, busy_since = 0; int last_cls = -1;
        unsigned inside = 1u; size_t ci = 1;  // the launch opens with the controller (its CTRL_BEG is t0)
        double busy = 0;
        for (auto& x : e) {
            if (x.t < t0) continue;
            if (x.code == CTRL_BEG && active == 0 && x.t > last_end) inside |= 1u;
            if ((x.code == KBEG || x.code == KEND) && !useful(x.aux)) { if (active == 0) inside |= fwbit(x.aux); continue; }
            if (x.code == KBEG) {
                if (active == 0) {
                    double g = (x.t - last_end) / 1e3;
                    if (g > 0) { auto& ga = L.gaps[gap_label(last_cls, x.aux, inside)]; ga.us += g; ga.n++; }
                    busy_since = x.t; inside = 0;
                }
                active++;
            } else if (x.code == KEND) {
                if (--active <= 0) { active = 0; busy += (x.t - busy_since) / 1e3; last_end = x.t; last_cls = x.aux; inside = 0; }
            }
        }
        if (active == 0 && t_end > last_end) { auto& ga = L.gaps[gap_label(last_cls, -1, inside | 1u)]; ga.us += (t_end - last_end) / 1e3; ga.n++; }
        (void)ci;
        L.busy_us = busy;
    }
    // CSV (raw timeline) for offline analysis
    if (const char* path = getenv("ANDES_STATS_CSV")) {
        if (FILE* f = fopen(path, "a")) {
            unsigned long long t0 = cbeg.empty() ? 0 : cbeg.front().first;
            fprintf(f, "L,%llu,%.2f,%.2f,%llu,%u,%u\n", total().launches, launch_us, L.host_submit_us, L.submits, nr, nev);
            for (auto& x : e) fprintf(f, "E,%llu,%.3f,%u,%u,%u,%u\n", total().launches, ((long long)(x.t - t0)) / 1e3, x.code, x.round, x.aux, x.aux2);
            auto relt = [&](unsigned long long t) { return t ? ((long long)(t - t0)) / 1e3 : -1.0; };
#ifdef ANDES_STATS_TASKTIME
            {
                std::vector<unsigned long long> a(TT_NK * TT_RMAX), b(TT_NK * TT_RMAX), c(TT_NK * TT_RMAX), h((size_t)TT_NK * TT_RMAX * TT_NB);
                cudaMemcpyFromSymbol(a.data(), tt_ns, 8 * a.size()); cudaMemcpyFromSymbol(b.data(), tt_n, 8 * b.size());
                cudaMemcpyFromSymbol(c.data(), tt_max, 8 * c.size()); cudaMemcpyFromSymbol(h.data(), tt_hist, 8 * h.size());
                for (uint32_t k = 0; k < TT_NK; ++k) for (uint32_t r = 0; r < std::min(nr, TT_RMAX); ++r) {
                    size_t i = (size_t)k * TT_RMAX + r; if (!b[i]) continue;
                    fprintf(f, "T,%llu,%u,%u,%llu,%.3f,%.3f", total().launches, r, k, b[i], a[i] / 1e3 / b[i], c[i] / 1e3);
                    for (uint32_t q = 0; q < TT_NB; ++q) fprintf(f, ",%llu", h[i * TT_NB + q]);
                    fprintf(f, "\n");
                }
            }
#endif
            for (uint32_t r = 0; r < nr; ++r) fprintf(f, "R,%llu,%u,%llu,%.3f,%llu,%.3f,%llu,%.3f,%.3f\n", total().launches, r, rt[r], mn[r] / 1e3, mc[r], fn[r] / 1e3, fc[r], relt(we[r]), relt(ae[r]));
            fclose(f);
        }
    }
    // accumulate
    Agg& T = total();
    T.launches += L.launches; T.submits += L.submits; T.rounds += L.rounds; T.drain_rounds += L.drain_rounds;
    T.single_rounds += L.single_rounds; T.ring_overflow += L.ring_overflow; T.span_us += L.span_us; T.busy_us += L.busy_us;
    T.drain_round_us += L.drain_round_us; T.host_launch_us += L.host_launch_us; T.host_submit_us += L.host_submit_us;
    T.sub_us += L.sub_us; T.sub_n += L.sub_n; T.sub_gap_us += L.sub_gap_us; T.sub_mal_us += L.sub_mal_us; T.sub_mal_cnt += L.sub_mal_cnt; T.outside_us += L.outside_us;
    T.mal1_us += L.mal1_us; T.free1_us += L.free1_us; T.mal1_n += L.mal1_n; T.free1_n += L.free1_n;
    for (uint32_t c = 0; c < NCLS; ++c) T.cls_launch[c] += L.cls_launch[c];
    for (int k = 0; k < (int)K_NCOUNT; ++k) T.counters[k] += L.counters[k];
    for (auto& g : L.gaps) { T.gaps[g.first].us += g.second.us; T.gaps[g.first].n += g.second.n; }
    for (auto& s : L.defer_sites) { auto& a = T.defer_sites[s.first]; a.name = s.second.name; a.line = s.second.line; a.count += s.second.count; a.us += s.second.us; }
    for (auto& s : L.malloc_sites) { auto& a = T.malloc_sites[s.first]; a.name = s.second.name; a.line = s.second.line; a.count += s.second.count; a.us += s.second.us; }
    if (!quiet()) {
        double idle = L.span_us - L.busy_us;
        printf("\n=== Andes Flow Profile (launch %llu) ===\n", T.launches - 1);
        printf("  device %.1f us | GPU busy %.1f us | idle %.1f us (%.1f%%) | rounds %llu (%llu drain-only) | host overhead %.1f us%s\n",
               L.span_us, L.busy_us, idle, L.span_us > 0 ? 100 * idle / L.span_us : 0.0, L.rounds, L.drain_rounds,
               L.host_launch_us + L.host_submit_us - L.span_us, L.ring_overflow ? " | RING OVERFLOW (partial)" : "");
        std::vector<std::pair<std::string, GapAgg>> v(L.gaps.begin(), L.gaps.end());
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.us > b.second.us; });
        for (size_t i = 0; i < v.size() && i < 3; ++i)
            printf("    idle: %-58s %9.1f us  x%-6llu (avg %.1f us)\n", v[i].first.c_str(), v[i].second.us, v[i].second.n, v[i].second.us / v[i].second.n);
    }
    reset_device(nr);
}

inline void report() {
    Agg& T = total();
    if (T.launches == 0) return;
    double idle = T.span_us - T.busy_us, host_over = T.host_launch_us + T.host_submit_us - T.span_us;
    double wall = T.span_us + std::max(0.0, host_over);
    printf("\n################ Andes Flow Profile — cumulative (%llu launch_tasks, %llu submits) ################\n", T.launches, T.submits);
    printf("  Wall (host submit+launch)  : %12.1f us\n", T.host_launch_us + T.host_submit_us);
    printf("  Device span                : %12.1f us\n", T.span_us);
    printf("    GPU busy (user kernels)  : %12.1f us  (%.1f%%)\n", T.busy_us, T.span_us > 0 ? 100 * T.busy_us / T.span_us : 0.0);
    printf("    GPU idle (framework)     : %12.1f us  (%.1f%%)\n", idle, T.span_us > 0 ? 100 * idle / T.span_us : 0.0);
    printf("  Outside controller span    : %12.1f us  (%.1f us per launch)\n", host_over, host_over / T.launches);
    printf("    submit kernels           : %12.1f us  (x%llu, avg %.1f us; mallocs inside x%llu %.1f us)\n",
           T.sub_us, T.sub_n, T.sub_n ? T.sub_us / T.sub_n : 0.0, T.sub_mal_cnt, T.sub_mal_us);
    printf("    submit -> controller gap : %12.1f us  (avg %.1f us per launch)\n", T.sub_gap_us, T.sub_gap_us / T.launches);
    printf("    host-only (launch+sync)  : %12.1f us  (avg %.1f us per launch; the first launch includes lazy module load)\n",
           T.outside_us, T.outside_us / T.launches);
    if (T.ring_overflow) printf("  NOTE: timeline ring overflowed in %llu launch(es); busy/idle are partial there\n", T.ring_overflow);
    printf("\n  Idle time by gap type (%% of device span)\n");
    std::vector<std::pair<std::string, GapAgg>> v(T.gaps.begin(), T.gaps.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.us > b.second.us; });
    for (size_t i = 0; i < v.size() && i < 12; ++i)
        printf("    %-60s %11.1f us %5.1f%%  x%-8llu avg %8.1f us\n", v[i].first.c_str(), v[i].second.us,
               T.span_us > 0 ? 100 * v[i].second.us / T.span_us : 0.0, v[i].second.n, v[i].second.us / v[i].second.n);
    printf("\n  Executor rounds            : %llu total, %llu single-task, %llu drain-only (%.1f us, %.1f%% of span)\n",
           T.rounds, T.single_rounds, T.drain_rounds, T.drain_round_us, T.span_us > 0 ? 100 * T.drain_round_us / T.span_us : 0.0);
    printf("  Kernel launches by class   :");
    for (uint32_t c = 1; c < NCLS; ++c) if (T.cls_launch[c]) printf(" %s=%llu", cls_name(c), T.cls_launch[c]);
    printf("\n  Launch paths               : typed-launch=%llu inline-spawn=%llu direct-submit=%llu defer=%llu\n",
           T.counters[K_TYPED_LAUNCH], T.counters[K_INLINE_LAUNCH], T.counters[K_DIRECT_SUBMIT], T.counters[K_DEFER]);
    auto sites = [&](const char* title, std::map<unsigned, SiteAgg>& m, bool timed) {
        if (m.empty()) return;
        std::vector<SiteAgg> s; for (auto& kv : m) s.push_back(kv.second);
        std::sort(s.begin(), s.end(), [&](auto& a, auto& b) { return timed ? a.us > b.us : a.count > b.count; });
        printf("\n  %s\n", title);
        for (size_t i = 0; i < s.size() && i < 8; ++i) {
            if (timed) printf("    %-36s line %5u  x%-9llu %11.1f us  avg %6.2f us\n", s[i].name.c_str(), s[i].line, s[i].count, s[i].us, s[i].us / s[i].count);
            else       printf("    %-36s line %5u  x%-9llu\n", s[i].name.c_str(), s[i].line, s[i].count);
        }
    };
    sites("defer() call sites (each parks a task in the holder queue until a drain round):", T.defer_sites, false);
    printf("\n  Allocator on single-task (critical-path) rounds: malloc x%llu %.1f us, free x%llu %.1f us\n",
           T.mal1_n, T.mal1_us, T.free1_n, T.free1_us);
    sites("malloc call sites on single-task rounds:", T.malloc_sites, true);
    printf("######################################################################################################\n");
    (void)wall;
}

}}  // namespace andes::fprof

#define ANDES_FPROF_SPAN(cls) ::andes::fprof::Span _andes_fprof_span(::andes::fprof::cls)
#ifdef ANDES_STATS_TASKTIME
#define ANDES_FPROF_TT(K) ::andes::fprof::TTScope _andes_fprof_tt_##K(::andes::fprof::K)
#else
#define ANDES_FPROF_TT(K) ((void)0)
#endif
#define ANDES_FPROF_COUNT(k) ::andes::fprof::count(::andes::fprof::k)
// Controller phase marker (uses the enclosing `round`).
#define ANDES_FPROF_PH(PH, Q, N) ::andes::fprof::ev(::andes::fprof::CTRL_PH, round, (::andes::fprof::PH << 8) | ((uint32_t)(Q) & 0xffu), \
    (uint32_t)((unsigned long long)(N) > 0xffffffffull ? 0xffffffffu : (unsigned long long)(N)), ::andes::fprof::now())
#define ANDES_FPROF_SUBMIT() ::andes::fprof::SubmitTimer _andes_fprof_submit
#define ANDES_FPROF_SUBMIT_SPAN() ::andes::fprof::SubmitSpan _andes_fprof_submit_span
#else
#define ANDES_FPROF_SUBMIT() ((void)0)
#define ANDES_FPROF_SUBMIT_SPAN() ((void)0)
#define ANDES_FPROF_SPAN(cls) ((void)0)
#define ANDES_FPROF_TT(K) ((void)0)
#define ANDES_FPROF_COUNT(k) ((void)0)
#define ANDES_FPROF_PH(PH, Q, N) ((void)0)
#endif
#endif
