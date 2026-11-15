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
 * Suspension points (a frontier entry or recurse functor whose only argument is
 * the state; in recurse the macros re-enqueue the running functor as a subtask):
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
 * k, Functor) (recurse, forking into another functor).
 *
 * In recurse, a suspension kills the task, so the suspended copy contributes
 * nothing downstream; the task that finishes the body returns the value the
 * downstream stage (e.g. a reduce) sees. Coroutine subtasks never fold under
 * .saturate() (each fork / spawn / resume is a real task); for a plain
 * divide-and-conquer reduction, recurse + reduce + .saturate() stays faster.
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
 *   - block<N> stages: the task's N threads run the coroutine together. Every
 *     macro is team-collective -- all N threads must reach it (team-uniform
 *     control flow, like a cooperative-groups sync), rank 0's state is the one
 *     saved / forked / spawned, and conditions that steer control flow (AWAIT,
 *     JOIN, the stop check, coro_lost(ctx, st)) are rank 0's, broadcast over
 *     ctx.get_block_team(). cooperative-groups teams (get_block_team,
 *     get_tile_team) and light teams (get_light_tile_team, get_full_block_team)
 *     work between suspensions as in any other functor.
 *   - When the flow's stop scope is stopped, suspensions re-enqueue nothing and
 *     the task ends; a coroutine frontier then runs one drain round in which
 *     every queued entry runs and sees ctx.stop_requested() (for checkpointing).
 */
#ifndef ANDES_CORO_CUH
#define ANDES_CORO_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

// Re-enqueue this coroutine with state s: a new frontier entry, or (recurse)
// the running functor as a subtask via ctx.respawn.
template <typename Ctx, typename State>
__device__ inline void enqueue(Ctx& ctx, const State& s) {
    if constexpr (requires { ctx.respawn(s); }) ctx.respawn(s);
    else ctx.spawn(s);
}
// Yield with state s: ctx.yield(s) (frontier) or ctx.yield_self(s) (recurse).
template <typename Ctx, typename State>
__device__ inline bool yield_state(Ctx& ctx, const State& s) {
    if constexpr (requires { ctx.yield_self(s); }) return ctx.yield_self(s);
    else return ctx.yield(s);
}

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

// ---- teams (block<N> stages) -------------------------------------------------
// In a block<N> stage the N threads of a task run the coroutine together, and
// every suspension is team-collective: rank 0 (the leader) does the enqueue /
// frame bookkeeping, and the decisions that steer control flow are broadcast
// over the task's cooperative-groups tile, so the team stays converged. With
// block_size 1 all of this folds away at compile time.
// Contexts without a block_size (e.g. recurse's serial fold) run one thread.
template <typename C, typename = void>
struct team_size { static constexpr uint32_t value = 1; };
template <typename C>
struct team_size<C, std::void_t<decltype(C::block_size)>> { static constexpr uint32_t value = C::block_size; };
template <typename Ctx>
inline constexpr uint32_t team_size_v = team_size<std::decay_t<Ctx>>::value;

template <typename Ctx>
__device__ __forceinline__ bool leader(const Ctx& ctx) {
    if constexpr (team_size_v<Ctx> > 1) return ctx.get_block_rank() == 0;
    else return true;
}

/// Rank 0's value of v, on every thread of the task's team.
template <typename Ctx, typename T>
__device__ __forceinline__ T team_bcast(const Ctx& ctx, const T& v) {
    if constexpr (team_size_v<Ctx> > 1) {
        static_assert(std::is_trivially_copyable_v<T>, "andes coro: team broadcast needs a trivially copyable type");
        constexpr uint32_t W = (uint32_t)((sizeof(T) + 3) / 4);
        uint32_t w[W] = {};
        memcpy(w, &v, sizeof(T));
        auto team = ctx.get_block_team();
#pragma unroll
        for (uint32_t i = 0; i < W; ++i) w[i] = team.shfl(w[i], 0);
        T out;
        memcpy(&out, w, sizeof(T));
        return out;
    } else {
        return v;
    }
}
template <typename Ctx>
__device__ __forceinline__ bool team_bool(const Ctx& ctx, bool b) {
    if constexpr (team_size_v<Ctx> > 1) return team_bcast(ctx, (uint32_t)b) != 0u;
    else return b;
}

// Team-collective wrappers behind the macros.
template <typename Ctx, typename... A>
__device__ __forceinline__ void yield(Ctx& ctx, A... a) {       // explicit form: ctx.yield(a...)
    if (leader(ctx)) ctx.yield(a...);
    else ctx.kill_task();
}
template <typename Ctx, typename State>
__device__ __forceinline__ void yield_st(Ctx& ctx, const State& st) {
    if (leader(ctx)) yield_state(ctx, st);
    else ctx.kill_task();
}
template <typename Ctx, typename State>
__device__ __forceinline__ void spawn(Ctx& ctx, State& st, const State& child, bool race) {
    if (leader(ctx)) spawn_child(ctx, st, child, race);
}
template <typename Ctx, typename State>
__device__ __forceinline__ bool join(Ctx& ctx, State& st) {
    if constexpr (team_size_v<Ctx> > 1) {
        const bool go = team_bool(ctx, leader(ctx) ? join_arrive(ctx, st) : false);
        if (!go) { ctx.kill_task(); return false; }
        st.join = team_bcast(ctx, st.join);               // the leader's results, on every thread
        return true;
    } else {
        return join_arrive(ctx, st);
    }
}
template <typename Ctx, typename State, typename V>
__device__ __forceinline__ void ret(Ctx& ctx, const State& st, const V& v) {
    if (leader(ctx)) deliver(ctx, st, v);
    ctx.kill_task();
}
template <typename Ctx, typename State>
__device__ __forceinline__ void give_up(Ctx& ctx, const State& st) {
    if (leader(ctx)) abandon(ctx, st);
    ctx.kill_task();
}
template <typename Ctx, typename State, typename Ck>
__device__ __forceinline__ void yield_or_save(Ctx& ctx, const State& st, Ck* ck) {
    if (leader(ctx)) { if (!yield_state(ctx, st)) ck->push(st); }
    else ctx.kill_task();
}
template <typename Ctx, typename State, typename Ck>
__device__ __forceinline__ bool save_if_stopping(Ctx& ctx, const State& st, Ck* ck) {
    if (!team_bool(ctx, ctx.stop_requested())) return false;
    if (leader(ctx)) ck->push(st);
    ctx.kill_task();
    return true;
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
/// Team form for block<N> stages: every thread of the task gets the same answer.
template <typename Ctx, typename State>
__device__ inline bool coro_lost(const Ctx& ctx, const State& st) {
    return coro_detail::team_bool(ctx, coro_detail::race_lost(st));
}

}  // namespace andes

// ---------------------------------------------------------------------------
#define ANDES_CORO_BEGIN(st) switch ((st).pc) { case 0:
#define ANDES_CORO_END() }

/// Yield: continue on the next line in a later round.
#define ANDES_CORO_YIELD(ctx, st)                                                \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        ::andes::coro_detail::yield_st(ctx, st);                                 \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)
#define ANDES_CORO_YIELD_AS(ctx, st, ...)                                        \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        ::andes::coro_detail::yield(ctx, __VA_ARGS__);                           \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)

/// Stateful fork: k copies of this coroutine continue on the next line, each
/// with st.branch = 0..k-1; this task ends. (Detached copies: do not use inside
/// a SPAWN child, whose single result slot the copies would share.)
#define ANDES_CORO_FORK(ctx, st, k)                                              \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (::andes::coro_detail::leader(ctx) && !(ctx).stop_requested()) {     \
            const uint32_t andes_fork_k_ = (uint32_t)(k);                        \
            for (uint32_t andes_b_ = 0; andes_b_ < andes_fork_k_; ++andes_b_) {   \
                (st).branch = andes_b_;                                          \
                ::andes::coro_detail::enqueue(ctx, st);                          \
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
        if (::andes::coro_detail::leader(ctx) && !(ctx).stop_requested()) {     \
            uint32_t andes_m_ = (uint32_t)(mask);                                \
            while (andes_m_) {                                                   \
                (st).branch = (uint32_t)(__ffs(andes_m_) - 1);                   \
                andes_m_ &= andes_m_ - 1u;                                       \
                ::andes::coro_detail::enqueue(ctx, st);                          \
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
        if (::andes::coro_detail::leader(ctx) && !(ctx).stop_requested()) {     \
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
#define ANDES_CORO_SPAWN(ctx, st, child) ::andes::coro_detail::spawn(ctx, st, child, false)
/// Start a child of a race: the first child to RETURN wins, the rest can stop
/// early (andes::coro_lost(st)).
#define ANDES_CORO_SPAWN_ANY(ctx, st, child) ::andes::coro_detail::spawn(ctx, st, child, true)

/// Wait for this coroutine's children; continues on the next line with
/// st.join.result[] (race: result[0] and st.join.winner).
#define ANDES_CORO_JOIN(ctx, st)                                                 \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        if (!::andes::coro_detail::join(ctx, st)) return {};                     \
        case __LINE__:;                                                          \
    } while (0)

/// Finish, delivering v to the parent's join slot (or the root out pointer).
#define ANDES_CORO_RETURN(ctx, st, v)                                            \
    do {                                                                         \
        ::andes::coro_detail::ret(ctx, st, v);                                   \
        return {};                                                               \
    } while (0)
/// Finish without a result (e.g. a child that lost its race).
#define ANDES_CORO_ABANDON(ctx, st)                                              \
    do {                                                                         \
        ::andes::coro_detail::give_up(ctx, st);                                  \
        return {};                                                               \
    } while (0)

/// Wait until `cond` holds; re-checked once per round (it may read st).
#define ANDES_CORO_AWAIT(ctx, st, cond)                                          \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        case __LINE__:                                                           \
        if (!::andes::coro_detail::team_bool(ctx, (cond))) {                    \
            ::andes::coro_detail::yield_st(ctx, st);                             \
            return {};                                                           \
        }                                                                        \
    } while (0)

/// Yield, or -- when the flow is stopping -- save st into the checkpoint.
#define ANDES_CORO_YIELD_OR_SAVE(ctx, st, ck)                                    \
    do {                                                                         \
        (st).pc = __LINE__;                                                      \
        ::andes::coro_detail::yield_or_save(ctx, st, ck);                        \
        return {};                                                               \
        case __LINE__:;                                                          \
    } while (0)
/// At entry: when the flow is stopping (the drain round), save st and end.
#define ANDES_CORO_SAVE_IF_STOPPING(ctx, st, ck)                                 \
    do {                                                                         \
        if (::andes::coro_detail::save_if_stopping(ctx, st, ck)) return {};      \
    } while (0)

#endif  // ANDES_CORO_CUH
