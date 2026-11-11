// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file coro.cuh
 * @brief Stackless coroutines for frontier (and recurse) functors: resume a
 * task where it yielded, fork it statefully, fork-join with results, race
 * children, await a value, and checkpoint on stop.
 *
 * CUDA device code has no C++20 coroutines (nvcc: "device code does not
 * support coroutines") and a GPU thread's registers and stack cannot be saved,
 * so a suspended task is resumed as a NEW task. These macros make the new task
 * continue right after the suspension point: the task's state is a struct
 * derived from andes::coro_state, its `pc` records the resume point, and
 * ANDES_CORO_BEGIN switches to it (protothreads / Boost.Asio `coroutine`).
 *
 *   struct S : andes::coro_state { uint32_t i; ... };
 *   struct F {
 *       template<class Ctx>
 *       __device__ CudaTuple<> operator()(Ctx& ctx, S st) {
 *           ANDES_CORO_BEGIN(st);
 *               for (st.i = 0; st.i < N; ++st.i) {
 *                   work(st);
 *                   if (slice.should_yield(ctx)) ANDES_CORO_YIELD(ctx, st);   // resumes here
 *               }
 *           ANDES_CORO_END();
 *           ctx.kill_task();
 *           return wrap();
 *       }
 *   };
 *
 * Suspension points (frontier entries whose only argument is the state):
 *   ANDES_CORO_YIELD(ctx, st)            continue in a later round
 *   ANDES_CORO_FORK(ctx, st, k)          k copies continue here, st.branch = 0..k-1
 *   ANDES_CORO_FORK_EACH(ctx, st, mask)  one copy per set bit, st.branch = the bit index
 *   ANDES_CORO_SPAWN(ctx, st, child)     start a child coroutine (result slot = order)
 *   ANDES_CORO_SPAWN_ANY(ctx, st, child) same, for a race (first result wins)
 *   ANDES_CORO_JOIN(ctx, st)             wait for the children; results in st.join.result[]
 *                                        (for a race: result[0], winner in st.join.winner)
 *   ANDES_CORO_RETURN(ctx, st, v)        finish, delivering v to the parent (or root out)
 *   ANDES_CORO_AWAIT(ctx, st, cond)      wait (re-checked every round) until cond holds
 *   ANDES_CORO_YIELD_OR_SAVE(ctx, st, ck) yield; if the flow is stopping, save st to ck
 *   ANDES_CORO_SAVE_IF_STOPPING(ctx, st, ck)  at entry: save st to ck and end if stopping
 * General forms: ANDES_CORO_YIELD_AS(ctx, st, args...) = ctx.yield(args...) (any
 * frontier entry, or recurse with (Functor{}, st)), ANDES_CORO_FORK_AS(ctx, st,
 * k, Functor) for recurse.
 *
 * Rules (enforced by the compiler where it can):
 *   - Everything used after a suspension must live in the state struct; locals
 *     are re-created on every resume (a local with an initializer between BEGIN
 *     and a suspension is a compile error: "jump bypasses initialization").
 *   - One suspension per source line (the resume label is __LINE__).
 *   - Suspensions only in the functor body, not in helpers or a nested switch.
 *   - The functor's return type is spelled out (suspensions return `{}`).
 *   - A resume starts in the next round (~10-30 us); keep slices >= 100s of us.
 *   - SPAWN / JOIN / RETURN: parent and children are the same coroutine (one
 *     frontier). A parent's frame (allocated at its first SPAWN, freed by the
 *     last arrival) holds its suspended state; only functors that SPAWN pay for
 *     the allocator call. Up to K children per JOIN (andes::coro_join<R, K>).
 *     For a pure divide-and-conquer reduction, recurse + reduce is ~7% faster
 *     (no frame allocation); use SPAWN/JOIN when you need the parent's state
 *     after the join, a race, or a result other tasks AWAIT.
 *   - When the flow's stop scope is stopped, suspensions re-enqueue nothing and
 *     the task ends; a coroutine frontier then runs one drain round in which
 *     every queued entry runs and sees ctx.stop_requested() (for checkpointing).
 */
#ifndef ANDES_CORO_CUH
#define ANDES_CORO_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <andes/utils/global_allocator.cuh>

namespace andes {

/// Base of a coroutine state struct: 4 bytes (join links live in coro_join, so
/// only coroutines that SPAWN pay for them).
struct coro_state {
    uint32_t pc : 20 = 0;     ///< resume point (0 = start; a source line < 2^20)
    uint32_t branch : 12 = 0; ///< which copy after ANDES_CORO_FORK / FORK_EACH (< 4096)
};

/// Result slots of a coroutine that SPAWNs children (a member named `join`).
template <typename R, uint32_t K>
struct coro_join {
    using result_type = R;
    static constexpr uint32_t max_children = K;
    R result[K];
    uint32_t n = 0;                   ///< children spawned for the current join
    uint32_t winner = 0xFFFFFFFFu;    ///< race: slot of the winning child
    void* frame = nullptr;            ///< live frame between first SPAWN and JOIN
    void* parent = nullptr;           ///< this coroutine's parent frame, or a root `R*`
    uint32_t slot = 0;                ///< this coroutine's slot in the parent's join
};

static constexpr uint32_t CORO_ROOT_SLOT = 0xFFFFFFFFu;

/// Root coroutine: ANDES_CORO_RETURN writes its value to *out.
template <typename State, typename R>
__host__ __device__ inline void coro_set_root_out(State& st, R* out) {
    st.join.parent = out;
    st.join.slot = CORO_ROOT_SLOT;
}

/// A value one coroutine sets and others ANDES_CORO_AWAIT (device memory).
template <typename T>
struct coro_promise {
    T value;
    unsigned int is_ready;
    __device__ void set(const T& v) {
        value = v;
        __threadfence();
        atomicExch(&is_ready, 1u);
    }
    __device__ bool ready() const { return *reinterpret_cast<const volatile unsigned int*>(&is_ready) != 0u; }
    __device__ T get() const { __threadfence(); return *reinterpret_cast<const volatile T*>(&value); }
};

/// Saved coroutine states (device-resident; create/read on the host).
template <typename State>
struct coro_checkpoint {
    State* data;
    uint32_t capacity;
    uint32_t count;
    uint32_t overflow;

    __device__ void push(const State& s) {
        const uint32_t i = atomicAdd(&count, 1u);
        if (i < capacity) data[i] = s;
        else atomicAdd(&overflow, 1u);
    }
    __device__ uint32_t size() const { return count < capacity ? count : capacity; }

    /// Host: allocate a checkpoint for up to `cap` states (device memory).
    __host__ static coro_checkpoint* create(uint32_t cap) {
        coro_checkpoint h{};
        cudaMalloc(&h.data, sizeof(State) * (cap ? cap : 1));
        h.capacity = cap;
        coro_checkpoint* d = nullptr;
        cudaMalloc(&d, sizeof(coro_checkpoint));
        cudaMemcpy(d, &h, sizeof(h), cudaMemcpyHostToDevice);
        return d;
    }
    /// Host: number of saved states (and whether any were lost to overflow).
    __host__ static uint32_t saved(const coro_checkpoint* d, uint32_t* lost = nullptr) {
        coro_checkpoint h{};
        cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost);
        if (lost) *lost = h.overflow;
        return h.count < h.capacity ? h.count : h.capacity;
    }
    /// Host: forget the saved states.
    __host__ static void clear(coro_checkpoint* d) {
        cudaMemset(&d->count, 0, 2 * sizeof(uint32_t));
    }
    __host__ static void destroy(coro_checkpoint* d) {
        coro_checkpoint h{};
        cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost);
        cudaFree(h.data);
        cudaFree(d);
    }
};

namespace coro_detail {

template <typename State>
using join_t = std::decay_t<decltype(std::declval<State&>().join)>;

/// A parent's join frame: arrivals outstanding (children + the parent itself),
/// race flags, the children's results, and the parent's suspended state.
template <typename State>
struct frame {
    using J = join_t<State>;
    using R = typename J::result_type;
    unsigned int pending;
    unsigned int flags;       // bit 0: parent suspended (state stored), bit 1: a race was won
    unsigned int race;        // 1: first result wins
    unsigned int winner;
    R results[J::max_children];
    State parent;
};
constexpr unsigned int F_PARENT = 1u, F_WON = 2u;

template <typename Ctx, typename State>
__device__ inline void enqueue(Ctx& ctx, const State& s) { ctx.spawn(s); }

template <typename State>
__device__ inline void arrive_and_maybe_free(frame<State>* f) {
    __threadfence();
    if (atomicSub(&f->pending, 1u) == 1u) andes::global_free(f);
}

// Race arrival: the last one out resumes a suspended parent that nobody won for.
template <typename Ctx, typename State>
__device__ inline void race_arrive(Ctx& ctx, frame<State>* f);

// SPAWN: start a child; the parent's frame is created at its first child.
template <typename Ctx, typename State>
__device__ inline void spawn_child(Ctx& ctx, State& st, State child, bool race) {
    using F = frame<State>;
    auto& j = st.join;
    if (j.frame == nullptr) {
        F* f = static_cast<F*>(andes::global_malloc(sizeof(F)));
        if (f == nullptr) { printf("andes coro: join frame allocation failed\n"); return; }
        f->pending = 1u;              // the parent's own arrival at JOIN
        f->flags = 0u;
        f->race = race ? 1u : 0u;
        f->winner = CORO_ROOT_SLOT;
        j.frame = f;
        j.n = 0;
    }
    F* f = static_cast<F*>(j.frame);
    if (j.n >= join_t<State>::max_children) { printf("andes coro: more than %u children in one join\n", (unsigned)join_t<State>::max_children); return; }
    atomicAdd(&f->pending, 1u);
    child.pc = 0;
    child.join.parent = f;
    child.join.slot = j.n++;
    child.join.frame = nullptr;
    child.join.n = 0;
    enqueue(ctx, child);
}

// Resume a suspended parent: hand it the results, then queue it.
template <typename Ctx, typename State>
__device__ inline void resume_parent(Ctx& ctx, frame<State>* f) {
    State p = f->parent;
    for (uint32_t i = 0; i < p.join.n; ++i) p.join.result[i] = f->results[i];
    p.join.winner = f->winner;
    p.join.frame = nullptr;
    enqueue(ctx, p);
}

template <typename Ctx, typename State>
__device__ inline void race_arrive(Ctx& ctx, frame<State>* f) {
    __threadfence();
    if (atomicSub(&f->pending, 1u) == 1u) {
        __threadfence();
        if (f->winner == CORO_ROOT_SLOT && (*reinterpret_cast<volatile unsigned int*>(&f->flags) & F_PARENT))
            resume_parent(ctx, f);                         // no child won: parent resumes, winner = none
        andes::global_free(f);
    }
}

// JOIN: the parent arrives. Returns true if it continues now (all children
// done, or a race already won), false if it suspended (a child resumes it).
template <typename Ctx, typename State>
__device__ inline bool join_arrive(Ctx& ctx, State& st) {
    using F = frame<State>;
    F* f = static_cast<F*>(st.join.frame);
    if (f == nullptr) return true;                         // no children
    f->parent = st;                                        // suspended state (pc set by the macro)
    __threadfence();
    if (f->race) {
        const unsigned int old = atomicOr(&f->flags, F_PARENT);
        if (old & F_WON) {                                 // a child already won: continue now
            st.join.result[0] = f->results[0];
            st.join.winner = f->winner;
            st.join.frame = nullptr;
            arrive_and_maybe_free(f);
            return true;
        }
        if (atomicSub(&f->pending, 1u) == 1u) {            // every child already left, none won
            st.join.winner = CORO_ROOT_SLOT;
            st.join.frame = nullptr;
            andes::global_free(f);
            return true;
        }
        ctx.kill_task();                                   // the winner (or the last child out) resumes us
        return false;
    }
    if (atomicSub(&f->pending, 1u) == 1u) {                // every child already returned
        __threadfence();
        for (uint32_t i = 0; i < st.join.n; ++i) st.join.result[i] = f->results[i];
        st.join.frame = nullptr;
        andes::global_free(f);
        return true;
    }
    ctx.kill_task();                                       // the last child will resume us
    return false;
}

// RETURN: deliver v to the parent's slot (or the root out pointer).
template <typename Ctx, typename State, typename V>
__device__ inline void deliver(Ctx& ctx, const State& st, const V& v) {
    using F = frame<State>;
    using R = typename join_t<State>::result_type;
    if (st.join.parent == nullptr) return;
    if (st.join.slot == CORO_ROOT_SLOT) { *static_cast<R*>(st.join.parent) = static_cast<R>(v); return; }
    F* f = static_cast<F*>(st.join.parent);
    if (f->race) {
        if (atomicCAS(&f->winner, CORO_ROOT_SLOT, st.join.slot) == CORO_ROOT_SLOT) {   // first result wins
            f->results[0] = static_cast<R>(v);
            __threadfence();
            const unsigned int old = atomicOr(&f->flags, F_WON);
            if (old & F_PARENT) resume_parent(ctx, f);    // parent already suspended
        }
        race_arrive(ctx, f);
        return;
    }
    f->results[st.join.slot] = static_cast<R>(v);
    __threadfence();
    if (atomicSub(&f->pending, 1u) == 1u) {                // last arrival: the parent is suspended
        __threadfence();
        resume_parent(ctx, f);
        andes::global_free(f);
    }
}

// A child leaves without a result (a lost race, or nothing found).
template <typename Ctx, typename State>
__device__ inline void abandon(Ctx& ctx, const State& st) {
    if (st.join.parent == nullptr || st.join.slot == CORO_ROOT_SLOT) return;
    frame<State>* f = static_cast<frame<State>*>(st.join.parent);
    if (f->race) race_arrive(ctx, f);
    else arrive_and_maybe_free(f);
}

template <typename State>
__device__ inline bool race_lost(const State& st) {
    if (st.join.parent == nullptr || st.join.slot == CORO_ROOT_SLOT) return false;
    const frame<State>* f = static_cast<const frame<State>*>(st.join.parent);
    return f->race && (*reinterpret_cast<const volatile unsigned int*>(&f->flags) & F_WON) != 0u;
}

}  // namespace coro_detail

/// True when this coroutine is a child of a race that a sibling already won.
template <typename State>
__device__ inline bool coro_lost(const State& st) { return coro_detail::race_lost(st); }

}  // namespace andes

// ---------------------------------------------------------------------------
#define ANDES_CORO_BEGIN(st) switch ((st).pc) { case 0:
#define ANDES_CORO_END() }

/// Yield: continue on the next line in a later round.
#define ANDES_CORO_YIELD(ctx, st) ANDES_CORO_YIELD_AS(ctx, st, st)
#define ANDES_CORO_YIELD_AS(ctx, st, ...)                                        \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        (ctx).yield(__VA_ARGS__);                                                \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)

/// Stateful fork: k copies of this coroutine continue on the next line, each
/// with st.branch = 0..k-1; this task ends. (Detached copies: do not use inside
/// a SPAWN child, whose single result slot the copies would share.)
#define ANDES_CORO_FORK(ctx, st, k)                                              \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (!(ctx).stop_requested()) {                                           \
            const uint32_t andes_fork_k_ = (uint32_t)(k);                        \
            for (uint32_t andes_b_ = 0; andes_b_ < andes_fork_k_; ++andes_b_) {   \
                (st).branch = andes_b_;                                          \
                (ctx).spawn(st);                                                 \
            }                                                                    \
        }                                                                        \
        (ctx).kill_task();                                                       \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)
/// Stateful fork over the set bits of `mask`: one copy per set bit continues
/// on the next line with st.branch = that bit's index (no per-copy search);
/// this task ends.
#define ANDES_CORO_FORK_EACH(ctx, st, mask)                                      \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (!(ctx).stop_requested()) {                                           \
            uint32_t andes_m_ = (uint32_t)(mask);                                \
            while (andes_m_) {                                                   \
                (st).branch = (uint32_t)(__ffs(andes_m_) - 1);                   \
                andes_m_ &= andes_m_ - 1u;                                       \
                (ctx).spawn(st);                                                 \
            }                                                                    \
        }                                                                        \
        (ctx).kill_task();                                                       \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)
/// Stateful fork in a recurse functor: k subtasks Functor{}(st copy).
#define ANDES_CORO_FORK_AS(ctx, st, k, Functor)                                  \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (!(ctx).stop_requested()) {                                           \
            const uint32_t andes_fork_k_ = (uint32_t)(k);                        \
            for (uint32_t andes_b_ = 0; andes_b_ < andes_fork_k_; ++andes_b_) {   \
                (st).branch = andes_b_;                                          \
                (ctx).subtask(Functor{}, st);                                    \
            }                                                                    \
        }                                                                        \
        (ctx).kill_task();                                                       \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)

/// Start a child coroutine (same coroutine type); its result lands in
/// st.join.result[order of SPAWN]. Not a suspension point.
#define ANDES_CORO_SPAWN(ctx, st, child) ::andes::coro_detail::spawn_child(ctx, st, child, false)
/// Start a child of a race: the first child to RETURN wins, the rest can stop
/// early (andes::coro_lost(st)).
#define ANDES_CORO_SPAWN_ANY(ctx, st, child) ::andes::coro_detail::spawn_child(ctx, st, child, true)

/// Wait for this coroutine's children; continues on the next line with
/// st.join.result[] (race: result[0] and st.join.winner).
#define ANDES_CORO_JOIN(ctx, st)                                                 \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (!::andes::coro_detail::join_arrive(ctx, st)) return {};              \
        case __LINE__:;                                                          \
    } while (0)

/// Finish, delivering v to the parent's join slot (or the root out pointer).
#define ANDES_CORO_RETURN(ctx, st, v)                                            \
    do {                                                                         \
        ::andes::coro_detail::deliver(ctx, st, v);                               \
        (ctx).kill_task();                                                       \
        return {};                                                               \
    } while (0)
/// Finish without a result (e.g. a child that lost its race).
#define ANDES_CORO_ABANDON(ctx, st)                                              \
    do {                                                                         \
        ::andes::coro_detail::abandon(ctx, st);                                  \
        (ctx).kill_task();                                                       \
        return {};                                                               \
    } while (0)

/// Wait until `cond` holds; re-checked once per round (it may read st).
#define ANDES_CORO_AWAIT(ctx, st, cond)                                          \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        case __LINE__:                                                           \
        if (!(cond)) { (ctx).yield(st); return {}; }                             \
    } while (0)

/// Yield, or -- when the flow is stopping -- save st into the checkpoint.
#define ANDES_CORO_YIELD_OR_SAVE(ctx, st, ck)                                    \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (!(ctx).yield(st)) (ck)->push(st);                                    \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)
/// At entry: when the flow is stopping (the drain round), save st and end.
#define ANDES_CORO_SAVE_IF_STOPPING(ctx, st, ck)                                 \
    do {                                                                         \
        if ((ctx).stop_requested()) { (ck)->push(st); (ctx).kill_task(); return {}; } \
    } while (0)

#endif  // ANDES_CORO_CUH
