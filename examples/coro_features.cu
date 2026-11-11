// coro_features — the coroutine toolkit (andes/utils/coro.cuh) in five demos,
// each checked against a known answer or a CPU reference.
//
//   1 fork        N-queens: every decision forks one copy per legal column
//   2 fork-join   fib(n): spawn two children, join, add their results
//   3 race        four searches; the first hit wins, the others stop early
//   4 await       sixteen consumers wait for a value a producer computes slowly
//   5 checkpoint  a deadline stops a search, its states are saved, a second
//                 launch resumes them and finishes with the exact answer
#include <andes/andes.cuh>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace andes;

static int g_failures = 0;
static void report(const char* name, bool ok, const char* detail) {
    printf("[%-10s] %s  %s\n", name, ok ? "PASS" : "FAIL", detail);
    if (!ok) ++g_failures;
}
__device__ __forceinline__ void spin_ns(unsigned long long ns) {
    const unsigned long long t0 = deadline::now_ns();
    while (deadline::now_ns() - t0 < ns) {}
}
__host__ __device__ inline uint32_t collatz_len(uint64_t n) {
    uint32_t len = 1;
    while (n != 1) { n = (n & 1) ? 3 * n + 1 : n / 2; ++len; }
    return len;
}

// ===========================================================================
// 1. Stateful fork: N-queens. The whole search state is the coroutine state;
//    ANDES_CORO_FORK_EACH makes one copy per legal column (a set bit), each
//    continuing from the fork with st.branch = its column. A dead end forks
//    nothing, so that copy just ends.
// ===========================================================================
constexpr int NQ = 10;
__device__ unsigned long long d_nq_solutions, d_nq_forks;

struct QState : coro_state {
    uint32_t row, cols, d1, d2;
};
struct Queens {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, QState st) {
        ANDES_CORO_BEGIN(st);
            while (st.row < NQ) {
                atomicAdd(&d_nq_forks, 1ull);
                // one copy per legal column; each continues below with st.branch = its column
                ANDES_CORO_FORK_EACH(ctx, st, ~(st.cols | st.d1 | st.d2) & ((1u << NQ) - 1));
                {
                    const uint32_t bit = 1u << st.branch;
                    st.cols |= bit;
                    st.d1 = (st.d1 | bit) << 1;
                    st.d2 = (st.d2 | bit) >> 1;
                    ++st.row;
                }
            }
            atomicAdd(&d_nq_solutions, 1ull);                            // a full board
        ANDES_CORO_END();
        ctx.kill_task();
        return {};
    }
};
struct QCap { __device__ uint32_t operator()(QState) const { return 1u << 16; } };

static void demo_fork(andes::runtime& rt) {
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(d_nq_solutions, &z, 8); cudaMemcpyToSymbol(d_nq_forks, &z, 8);
    auto f = flow(rt).frontier(Queens{}, QCap{}).finalize();
    f.submit(QState{});
    rt.launch_tasks();
    unsigned long long sol = 0, forks = 0;
    cudaMemcpyFromSymbol(&sol, d_nq_solutions, 8); cudaMemcpyFromSymbol(&forks, d_nq_forks, 8);
    char buf[160]; snprintf(buf, sizeof buf, "%d-queens: %llu solutions (expect 724) from %llu forks", NQ, sol, forks);
    report("fork", sol == 724, buf);
}

// ===========================================================================
// 2. Fork-join with results: fib(n). SPAWN two children, JOIN, add. The parent
//    is suspended in a heap frame until its last child returns, then resumes.
// ===========================================================================
struct FibState : coro_state {
    uint32_t n;
    coro_join<uint64_t, 2> join;
};
struct Fib {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FibState st) {
        ANDES_CORO_BEGIN(st);
            if (st.n < 2) ANDES_CORO_RETURN(ctx, st, (uint64_t)st.n);
            { FibState a{}; a.n = st.n - 1; ANDES_CORO_SPAWN(ctx, st, a); }
            { FibState b{}; b.n = st.n - 2; ANDES_CORO_SPAWN(ctx, st, b); }
            ANDES_CORO_JOIN(ctx, st);                                    // resumes with both results
            ANDES_CORO_RETURN(ctx, st, st.join.result[0] + st.join.result[1]);
        ANDES_CORO_END();
        ctx.kill_task();
        return {};
    }
};
struct FibCap { __device__ uint32_t operator()(FibState) const { return 1u << 16; } };

static void demo_fork_join(andes::runtime& rt) {
    const uint32_t N = 18;
    uint64_t* d_out; cudaMalloc(&d_out, 8); cudaMemset(d_out, 0, 8);
    FibState root{}; root.n = N;
    coro_set_root_out(root, d_out);
    auto f = flow(rt).frontier(Fib{}, FibCap{}).finalize();
    f.submit(root);
    rt.launch_tasks();
    uint64_t got = 0; cudaMemcpy(&got, d_out, 8, cudaMemcpyDeviceToHost); cudaFree(d_out);
    uint64_t a = 0, b = 1; for (uint32_t i = 0; i < N; ++i) { uint64_t c = a + b; a = b; b = c; }
    char buf[160]; snprintf(buf, sizeof buf, "fib(%u) = %llu (expect %llu)", N, (unsigned long long)got, (unsigned long long)a);
    report("fork-join", got == a, buf);
}

// ===========================================================================
// 3. Race: four children search their own ranges for a number whose Collatz
//    chain is longer than T; the first to RETURN wins, the others see
//    coro_lost() at their next slice and abandon.
// ===========================================================================
constexpr uint32_t RACE_T = 440, RACE_RANGE = 250'000;
__device__ uint32_t d_race_scanned[4];
__device__ uint32_t d_race_result[2];      // number, winner

struct RaceState : coro_state {
    uint32_t role;                         // 0 = parent, 1 = child
    uint32_t lo, hi, i;
    coro_join<uint32_t, 4> join;
};
struct Race {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, RaceState st) {
        time_slice slice(100'000);
        ANDES_CORO_BEGIN(st);
            if (st.role == 0) {
                for (uint32_t c = 0; c < 4; ++c) {
                    RaceState ch{};
                    ch.role = 1; ch.lo = 1 + c * RACE_RANGE; ch.hi = ch.lo + RACE_RANGE;
                    ANDES_CORO_SPAWN_ANY(ctx, st, ch);
                }
                ANDES_CORO_JOIN(ctx, st);                                // first result wins
                d_race_result[0] = st.join.result[0];
                d_race_result[1] = st.join.winner;
            } else {
                for (st.i = st.lo; st.i < st.hi; ++st.i) {
                    if (collatz_len(st.i) > RACE_T) {
                        d_race_scanned[st.join.slot] = st.i - st.lo + 1;
                        ANDES_CORO_RETURN(ctx, st, st.i);
                    }
                    if (slice.expired()) {
                        d_race_scanned[st.join.slot] = st.i - st.lo + 1;
                        if (coro_lost(st)) ANDES_CORO_ABANDON(ctx, st);  // a sibling won: stop
                        ANDES_CORO_YIELD(ctx, st);
                    }
                }
                d_race_scanned[st.join.slot] = RACE_RANGE;
                ANDES_CORO_ABANDON(ctx, st);                             // nothing in range
            }
        ANDES_CORO_END();
        ctx.kill_task();
        return {};
    }
};
struct RaceCap { __device__ uint32_t operator()(RaceState) const { return 64; } };

static void demo_race(andes::runtime& rt) {
    std::vector<uint32_t> z(4, 0);
    cudaMemcpyToSymbol(d_race_scanned, z.data(), 16); cudaMemcpyToSymbol(d_race_result, z.data(), 8);
    auto f = flow(rt).frontier(Race{}, RaceCap{}).finalize();
    f.submit(RaceState{});
    rt.launch_tasks();
    uint32_t res[2], scanned[4];
    cudaMemcpyFromSymbol(res, d_race_result, 8); cudaMemcpyFromSymbol(scanned, d_race_scanned, 16);
    // CPU: the winner's number must be the first hit in its range.
    bool ok = res[1] < 4;
    if (ok) {
        const uint32_t lo = 1 + res[1] * RACE_RANGE;
        uint32_t first = 0;
        for (uint32_t n = lo; n < lo + RACE_RANGE && !first; ++n) if (collatz_len(n) > RACE_T) first = n;
        ok = (first == res[0]);
    }
    uint32_t total = 0; for (int c = 0; c < 4; ++c) total += scanned[c];
    char buf[200];
    snprintf(buf, sizeof buf, "winner child %u found %u (chain %u > %u); children scanned %u/%u/%u/%u of %u each",
             res[1], res[0], ok ? collatz_len(res[0]) : 0, RACE_T, scanned[0], scanned[1], scanned[2], scanned[3], RACE_RANGE);
    report("race", ok && total < 4 * RACE_RANGE, buf);
}

// ===========================================================================
// 4. Await: one producer sums Collatz lengths over a range in slices, then
//    sets a promise; sixteen consumers ANDES_CORO_AWAIT it.
// ===========================================================================
constexpr uint32_t AW_RANGE = 300'000;
__device__ coro_promise<unsigned long long> d_promise;
__device__ unsigned long long d_await_seen[16];
__device__ uint32_t d_await_checks[16];

struct AwState : coro_state {
    uint32_t role, id, i;                  // role 0 seed, 1 producer, 2 consumer
    unsigned long long acc;
};
struct Await {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, AwState st) {
        if (st.role == 0) {
            AwState p{}; p.role = 1; ctx.spawn(p);
            for (uint32_t c = 0; c < 16; ++c) { AwState w{}; w.role = 2; w.id = c; ctx.spawn(w); }
            ctx.kill_task();
            return {};
        }
        time_slice slice(100'000);
        if (st.role == 2) atomicAdd(&d_await_checks[st.id], 1u);
        ANDES_CORO_BEGIN(st);
            if (st.role == 1) {
                for (st.i = 1; st.i <= AW_RANGE; ++st.i) {
                    st.acc += collatz_len(st.i);
                    if (slice.expired()) ANDES_CORO_YIELD(ctx, st);
                }
                d_promise.set(st.acc);
            } else {
                ANDES_CORO_AWAIT(ctx, st, d_promise.ready());            // re-checked each round
                d_await_seen[st.id] = d_promise.get();
            }
        ANDES_CORO_END();
        ctx.kill_task();
        return {};
    }
};
struct AwCap { __device__ uint32_t operator()(AwState) const { return 64; } };

static void demo_await(andes::runtime& rt) {
    coro_promise<unsigned long long> zp{}; cudaMemcpyToSymbol(d_promise, &zp, sizeof zp);
    std::vector<unsigned long long> z(16, 0); cudaMemcpyToSymbol(d_await_seen, z.data(), 16 * 8);
    std::vector<uint32_t> zc(16, 0); cudaMemcpyToSymbol(d_await_checks, zc.data(), 16 * 4);
    auto f = flow(rt).frontier(Await{}, AwCap{}).finalize();
    f.submit(AwState{});
    rt.launch_tasks();
    std::vector<unsigned long long> seen(16); std::vector<uint32_t> checks(16);
    cudaMemcpyFromSymbol(seen.data(), d_await_seen, 16 * 8); cudaMemcpyFromSymbol(checks.data(), d_await_checks, 16 * 4);
    unsigned long long ref = 0; for (uint32_t n = 1; n <= AW_RANGE; ++n) ref += collatz_len(n);
    bool ok = true; for (auto v : seen) ok &= (v == ref);
    char buf[200];
    snprintf(buf, sizeof buf, "16 consumers saw %llu (expect %llu) after waiting %u..%u rounds",
             seen[0], ref, *std::min_element(checks.begin(), checks.end()), *std::max_element(checks.begin(), checks.end()));
    report("await", ok && checks[0] > 1, buf);
}

// ===========================================================================
// 5. Checkpoint: 64 Collatz-best searches under a 10 ms deadline save their
//    states when the flow stops; a second launch resumes them and finishes.
// ===========================================================================
constexpr uint32_t CK_TASKS = 64, CK_RANGE = 200'000;
constexpr uint64_t CK_BASE = 1'000'000;
struct CkState : coro_state {
    uint32_t task, i, seed;               // seed: 1 = start fresh, 2 = resume from the checkpoint
    uint64_t best;
    uint32_t best_len;
};
__device__ coro_checkpoint<CkState>* d_ck;
__device__ uint64_t d_ck_best[CK_TASKS];

struct Ck {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, CkState st) {
        if (st.seed == 1) {
            for (uint32_t t = 0; t < CK_TASKS; ++t) { CkState s{}; s.task = t; ctx.spawn(s); }
            ctx.kill_task(); return {};
        }
        if (st.seed == 2) {
            for (uint32_t k = 0; k < d_ck->size(); ++k) ctx.spawn(d_ck->data[k]);
            ctx.kill_task(); return {};
        }
        ANDES_CORO_SAVE_IF_STOPPING(ctx, st, d_ck);                      // queued when the stop came
        time_slice slice(200'000);
        ANDES_CORO_BEGIN(st);
            for (st.i = 0; st.i < CK_RANGE; ++st.i) {
                const uint64_t n = CK_BASE + (uint64_t)st.task * CK_RANGE + st.i;
                const uint32_t len = collatz_len(n);
                if (len > st.best_len) { st.best_len = len; st.best = n; }
                if (slice.expired()) ANDES_CORO_YIELD_OR_SAVE(ctx, st, d_ck);
            }
            d_ck_best[st.task] = st.best;
        ANDES_CORO_END();
        ctx.kill_task();
        return {};
    }
};
struct CkCap { __device__ uint32_t operator()(CkState) const { return CK_TASKS + 1; } };

static void demo_checkpoint(andes::runtime& rt) {
    auto* ck = coro_checkpoint<CkState>::create(4 * CK_TASKS);
    cudaMemcpyToSymbol(d_ck, &ck, sizeof ck);
    std::vector<uint64_t> z(CK_TASKS, 0); cudaMemcpyToSymbol(d_ck_best, z.data(), CK_TASKS * 8);
    auto src = stop_source::create();
    auto f = flow(rt).frontier(Ck{}, CkCap{}).finalize();
    f.set_stop_token(src);

    CkState seed{}; seed.seed = 1;
    src.set_deadline_from_now(10.0);
    f.submit(seed);
    rt.launch_tasks();
    uint32_t lost = 0;
    const uint32_t saved = coro_checkpoint<CkState>::saved(ck, &lost);
    std::vector<uint64_t> best(CK_TASKS);
    cudaMemcpyFromSymbol(best.data(), d_ck_best, CK_TASKS * 8);
    uint32_t done1 = 0; for (auto b : best) done1 += (b != 0);

    src.reset();                                                         // second launch: no deadline
    CkState resume{}; resume.seed = 2;
    f.submit(resume);
    rt.launch_tasks();
    cudaMemcpyFromSymbol(best.data(), d_ck_best, CK_TASKS * 8);

    uint32_t match = 0;
    for (uint32_t t = 0; t < CK_TASKS; ++t) {
        uint64_t b = 0; uint32_t bl = 0;
        for (uint32_t i = 0; i < CK_RANGE; ++i) {
            const uint64_t n = CK_BASE + (uint64_t)t * CK_RANGE + i;
            const uint32_t len = collatz_len(n);
            if (len > bl) { bl = len; b = n; }
        }
        match += (best[t] == b);
    }
    char buf[220];
    snprintf(buf, sizeof buf, "deadline: %u/%u finished, %u states saved (%u lost); resumed: %u/%u match the CPU",
             done1, CK_TASKS, saved, lost, match, CK_TASKS);
    report("checkpoint", saved + done1 == CK_TASKS && lost == 0 && match == CK_TASKS && saved > 0, buf);
    src.destroy();
    coro_checkpoint<CkState>::destroy(ck);
}

int main() {
    andes::runtime rt(andes::runtime_config{}.allocator_memory(4ULL << 30));
    demo_fork(rt);
    demo_fork_join(rt);
    demo_race(rt);
    demo_await(rt);
    demo_checkpoint(rt);
    printf("%s (%d failed)\n", g_failures == 0 ? "ALL PASS" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
