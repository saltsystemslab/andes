// coro_resume — long-running frontier tasks as stackless coroutines.
//
// 64 searches, each finding the number with the longest Collatz chain in its
// own range of numbers. A search is a coroutine with two phases:
//
//   scan    walk the range, remembering the best start so far (time-sliced:
//           it yields every ~200 us and is resumed mid-loop, at the next number)
//   verify  recompute the winner's chain length once (a second resume point)
//
// Run 1 lets every search finish and checks the results against the CPU.
// Run 2 gives the whole group a 15 ms device-clock deadline: every search stops
// cleanly at its next yield, and the progress it saved before stopping is shown.
#include <andes/andes.cuh>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace andes;

constexpr uint32_t N_TASKS = 64;
constexpr uint32_t RANGE   = 200'000;      // numbers per search
constexpr uint64_t BASE    = 1'000'000;    // first number searched

__host__ __device__ inline uint32_t collatz_len(uint64_t n) {
    uint32_t len = 1;
    while (n != 1) { n = (n & 1) ? 3 * n + 1 : n / 2; ++len; }
    return len;
}

// Per-search results and progress, written by the coroutine.
struct Result {
    uint64_t best;
    uint32_t best_len;
    uint32_t verified_len;
    uint32_t scanned;     // numbers scanned so far (saved at every yield)
    uint32_t slices;      // times the search ran (first run + resumes)
    uint32_t finished;
};
__device__ Result d_results[N_TASKS];

// The coroutine's state: everything that must survive a yield.
struct SearchState : andes::coro_state {
    uint32_t task;
    uint32_t i;           // position in the range
    uint64_t best;
    uint32_t best_len;
};

struct Search {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, SearchState st) {
        if (st.task == N_TASKS) {                       // seed entry: start the searches
            for (uint32_t t = 0; t < N_TASKS; ++t) {
                SearchState s{};
                s.task = t;
                ctx.spawn(s);
            }
            ctx.kill_task();
            return wrap();
        }
        Result& r = d_results[st.task];
        r.slices++;
        andes::time_slice slice(200'000);               // ~200 us per resume

        ANDES_CORO_BEGIN(st);
            // ---- phase 1: scan (resumes inside the loop) ----
            for (st.i = 0; st.i < RANGE; ++st.i) {
                const uint64_t n = BASE + (uint64_t)st.task * RANGE + st.i;
                const uint32_t len = collatz_len(n);
                if (len > st.best_len) { st.best_len = len; st.best = n; }
                if (slice.should_yield(ctx)) {
                    r.scanned = st.i + 1; r.best = st.best; r.best_len = st.best_len;
                    ANDES_CORO_YIELD(ctx, st);          // the next resume continues at st.i + 1
                }
            }
            r.scanned = RANGE; r.best = st.best; r.best_len = st.best_len;
            ANDES_CORO_YIELD(ctx, st);                  // let other searches run before verifying

            // ---- phase 2: verify (runs once, after the resume above) ----
            r.verified_len = collatz_len(st.best);
            r.finished = 1;
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

struct Capacity {
    __device__ uint32_t operator()(SearchState) const { return N_TASKS + 1; }
};

static void reset_results() {
    std::vector<Result> z(N_TASKS, Result{});
    cudaMemcpyToSymbol(d_results, z.data(), sizeof(Result) * N_TASKS);
}

int main() {
    andes::runtime rt(andes::runtime_config{}.allocator_memory(2ULL << 30));
    auto search = flow(rt).frontier(Search{}, Capacity{}).finalize();
    SearchState seed{};
    seed.task = N_TASKS;

    // ---------------- run 1: to completion ----------------
    reset_results();
    auto t0 = std::chrono::steady_clock::now();
    search.submit(seed);
    rt.launch_tasks();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<Result> res(N_TASKS);
    cudaMemcpyFromSymbol(res.data(), d_results, sizeof(Result) * N_TASKS);

    int ok = 0;
    uint32_t min_sl = ~0u, max_sl = 0;
    for (uint32_t t = 0; t < N_TASKS; ++t) {
        uint64_t best = 0; uint32_t best_len = 0;               // CPU reference
        for (uint32_t i = 0; i < RANGE; ++i) {
            const uint64_t n = BASE + (uint64_t)t * RANGE + i;
            const uint32_t len = collatz_len(n);
            if (len > best_len) { best_len = len; best = n; }
        }
        const Result& r = res[t];
        ok += (r.finished && r.best == best && r.best_len == best_len && r.verified_len == best_len);
        min_sl = std::min(min_sl, r.slices); max_sl = std::max(max_sl, r.slices);
    }
    printf("run 1: %u searches x %u numbers in %.1f ms; %d/%u match the CPU; each ran in %u-%u slices\n",
           N_TASKS, RANGE, ms, ok, N_TASKS, min_sl, max_sl);
    for (uint32_t t = 0; t < 3; ++t)
        printf("  search %u: best %llu (chain %u, verified %u), %u slices\n", t,
               (unsigned long long)res[t].best, res[t].best_len, res[t].verified_len, res[t].slices);

    // ---------------- run 2: group deadline ----------------
    auto group = stop_source::create();
    search.set_stop_token(group);
    reset_results();
    group.set_deadline_from_now(15.0);
    t0 = std::chrono::steady_clock::now();
    search.submit(seed);
    rt.launch_tasks();
    const double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    cudaMemcpyFromSymbol(res.data(), d_results, sizeof(Result) * N_TASKS);
    stop_reason why{};
    unsigned long long skipped = 0;
    const bool stopped = group.stopped(&why, &skipped);
    uint64_t scanned = 0; uint32_t finished = 0;
    for (const auto& r : res) { scanned += r.scanned; finished += r.finished; }
    printf("run 2: 15 ms deadline -> stopped=%s (%s) after %.1f ms; %u/%u searches finished, "
           "%.1f%% of all numbers scanned, %llu pending resumes dropped\n",
           stopped ? "yes" : "no", why == stop_reason::deadline ? "deadline" : "other", ms2,
           finished, N_TASKS, 100.0 * scanned / ((double)N_TASKS * RANGE), skipped);
    printf("  search 0 stopped at number %u of %u (best so far %llu, chain %u)\n",
           res[0].scanned, RANGE, (unsigned long long)res[0].best, res[0].best_len);
    group.destroy();

    const bool pass = ok == (int)N_TASKS && stopped && why == stop_reason::deadline && finished < N_TASKS;
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
