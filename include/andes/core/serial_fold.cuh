// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_SERIAL_FOLD_CUH
#define ANDES_SERIAL_FOLD_CUH

// Serial fold for recurse->reduce coarsening (Lever B, automatic).
//
// When a flow is recurse->reduce(R) and a recurse node's children are
// single-unit (DIMS<1>, block_size matches the parent — "child size matches
// current size"), then once the recurse frontier saturates the GPU the whole
// subtree can be evaluated inline on one thread instead of spawning a task per
// node (more parallelism past saturation only adds overhead). The subtree folds in
// registers and contributes to the real reducer exactly ONCE — no per-node
// malloc, enqueue atomic, or round dispatch, and the result routing is a
// structured return rather than the shared-reducer plumbing.
//
// Only reducers with a static combine(a,b) (the LambdaReducer family:
// sum_reducer, ...) fold; they combine in pure registers. Legacy accumulator
// structs (operator()(ctx,value) + get_result(), e.g. SumReduceU32) are NOT
// folded (holder_fold_api in task.cuh): their operator() is an atomic on the
// instance's own state, which on a local instance is undefined. fold_combine's
// instance-driving fallback below is kept for non-atomic custom reducers that
// reach it directly but is no longer used by the automatic fold.
//
// The user's recurse functor is UNCHANGED: it still calls ctx.subtask(child)
// and returns wrap(leaf_value) / a bare scalar. Run under a SerialFoldCtx, each
// ctx.subtask recursively evaluates the child and folds its value in; spawned
// and folded executions produce the same reduction by construction.

#include <cuda_runtime.h>
#include <andes/utils/stop_token.cuh>
#include <type_traits>
#include <andes/utils/tuple.cuh>
#include <andes/utils/dims.cuh>
#include <andes/core/future.cuh>   // andes::is_cuda_tuple (canonical CudaTuple trait)

namespace andes {

// is_cuda_tuple<T> (CudaTuple-vs-scalar detection) comes from future.cuh — used
// below so both serial_eval and the fold contribution preserve whatever shape a
// recurse body returns.

// Minimal context for driving a reducer's runtime operator() inline during a
// fold. Real reducers ignore the ctx (they touch only their accumulator) or use
// tid/task_id; the fold runs on a single collapsed thread, so 0 is correct.
// reducer detection (RecurseReduceInfo) probes operator() against THIS type, so
// any reducer that folds is guaranteed callable with it — hence it must expose
// every ctx accessor a reducer body might read (get_tid, get_task_id), or the
// probe would hard-error and break unrelated reduce flows.
struct FoldCtx {
    __device__ uint64_t get_tid() const { return 0; }
    __device__ uint64_t get_task_id() const { return 0; }
};

// Does reducer R expose a static combine(E,E)? (LambdaReducer family.) SFINAE-
// safe: legacy operator()-only reducers resolve to false and take the instance
// path below.
template<typename R, typename E, typename = void>
struct reducer_has_static_combine : std::false_type {};
template<typename R, typename E>
struct reducer_has_static_combine<R, E,
    std::void_t<decltype(R::combine(std::declval<E>(), std::declval<E>()))>>
    : std::true_type {};

// Identity value for the fold. Universal across both flavours: a default-
// constructed reducer's accumulator IS the identity (LambdaReducer sets it to
// IdentityFn{}(); a legacy accumulator struct zero/identity-inits its state),
// so get_result() on a fresh instance yields it without needing any static.
template<typename Reducer, typename E>
__device__ E fold_identity() {
    Reducer inst;
    return static_cast<E>(inst.get_result());
}

// Combine two already-reduced subtree values. Fast path: the static combine.
// Fallback: drive a fresh reducer instance through its runtime operator()
// (seed with a, merge b), exactly as the executor accumulates — so legacy
// reducers with no static combine still fold correctly.
template<typename Reducer, typename E>
__device__ E fold_combine(E a, E b) {
    if constexpr (reducer_has_static_combine<Reducer, E>::value) {
        return static_cast<E>(Reducer::combine(a, b));
    } else {
        Reducer inst;   // accumulator = identity
        FoldCtx c;
        inst(c, a);
        inst(c, b);
        return static_cast<E>(inst.get_result());
    }
}

template<typename E, typename Reducer, typename F, typename... Args>
__device__ E serial_eval(F func, Args... args);
template<typename E, typename Reducer, typename Promoter, typename F, typename... Args>
__device__ E serial_eval_promoting(Promoter* promoter, F func, Args... args);

// Context handed to a recurse functor during inline serial evaluation. Its
// ctx.subtask folds the child's subtree value into a register accumulator via
// fold_combine instead of enqueuing a task. Only the surface a single-unit
// recurse body uses (subtask / kill_task) is provided; anything else
// (cooperating-team ops) is excluded at the call site by the child-size gate,
// so those bodies never reach a SerialFoldCtx.
//
// ANDES_RECURSE_HEARTBEAT_NS: heartbeat period of a folding recurse task in ns
// (0 = never promote; a folded subtree then always runs to completion inline).
#ifndef ANDES_RECURSE_HEARTBEAT_NS
#define ANDES_RECURSE_HEARTBEAT_NS 0
#endif
/// Folding tasks that switched to split mode (all launches; read with
/// andes::heartbeat_splits()).
template<int = 0> __device__ unsigned long long heartbeat_splits_total = 0;
__host__ inline unsigned long long heartbeat_splits(bool reset = true) {
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, heartbeat_splits_total<0>, sizeof(v));
    if (reset) { const unsigned long long z = 0; cudaMemcpyToSymbol(heartbeat_splits_total<0>, &z, sizeof(z)); }
    return v;
}

// Heartbeat promotion (Promoter != void): the fold runs on behalf of a real
// recurse task (`promoter`, its context). Once that task has folded for a
// heartbeat period (promoter->heartbeat_split()), every further child is
// spawned as a real task instead of folded, so the thread unwinds quickly, the
// round can end, and the remaining subtrees run in parallel next round.
// The promoter pointer exists only in the promoting form, so the plain fold's
// per-frame context is exactly {acc}.
// The running recurse functor, so a coroutine body can re-enqueue itself
// without naming its own type (utils/coro.cuh): held by RecurseContext.
// Empty when Self is void.
template<typename Self> struct recurse_self_slot { const Self* coro_self_ = nullptr; };
template<> struct recurse_self_slot<void> {};

// The functor a recurse holder invokes (void when it has no `lambda`).
template<typename Holder, typename = void> struct recurse_self_of { using type = void; };
template<typename Holder>
struct recurse_self_of<Holder, std::void_t<decltype(std::declval<Holder&>().lambda)>> {
    using type = std::decay_t<decltype(std::declval<Holder&>().lambda)>;
};


template<typename P> struct FoldPromoterSlot { P* promoter = nullptr; };
template<> struct FoldPromoterSlot<void> {};

template<typename E, typename Reducer, typename Promoter = void>
struct SerialFoldCtx : FoldPromoterSlot<Promoter> {
    E acc;
    bool killed_ = false;     // the body called kill_task(): its own value is not contributed
    __device__ SerialFoldCtx() : acc(fold_identity<Reducer, E>()) {}
    __device__ explicit SerialFoldCtx(Promoter* p) : acc(fold_identity<Reducer, E>()) { this->promoter = p; }

    template<typename F, typename... Args>
    __device__ void subtask(F func, Args... args) {
        if constexpr (!std::is_void_v<Promoter>) {
            if (this->promoter->heartbeat_split()) { this->promoter->template subtask_impl<false>(func, args...); return; }
            acc = fold_combine<Reducer, E>(acc, serial_eval_promoting<E, Reducer>(this->promoter, func, args...));
        } else {
            acc = fold_combine<Reducer, E>(acc, serial_eval<E, Reducer>(func, args...));
        }
    }

    template<uint32_t M, typename F, typename... Args>
    __device__ void subtask(DIMS<M>, F func, Args... args) {
        subtask(func, args...);
    }

    // As in a real recurse task, a killed node contributes nothing itself (its
    // folded children still do).
    __device__ void kill_task() { killed_ = true; }

    // Stop-scope surface, so bodies that poll / yield also compile under a fold.
    // A folded subtree runs inline on one thread; it is not interrupted (the
    // fold only starts once the GPU is saturated, and the parent task's own
    // poll still applies before and after it). yield() continues inline.
    __device__ bool stop_requested() const { return false; }
    __device__ void request_stop() const {}
    __device__ stop_token get_stop_token() const { return stop_token{}; }
    __device__ stop_reason get_stop_reason() const { return stop_reason::none; }
    template<typename F, typename... Args>
    __device__ bool yield(F func, Args... args) { subtask(func, args...); return true; }

    // The fold collapses a whole subtree onto ONE logical thread, so tid 0 is
    // exact. A per-node task_id, however, is ill-defined once nodes are folded
    // together — return 0 so bodies that merely *read* get_task_id() still
    // compile/run under a fold. A recurrence whose RESULT depends on distinct
    // per-node task_ids is not fold-safe and must not be given a .saturate().
    __device__ uint64_t get_tid() const { return 0; }
    __device__ uint64_t get_task_id() const { return 0; }

    // Defensive stub: the automatic design never calls should_serialize (the
    // fold is driven by ctx.subtask + the saturation threshold, with no user serial
    // case). Provided only so a recurse body that *does* happen to branch on
    // ctx.should_serialize(n) still folds correctly — returning false makes it
    // fall through to its ctx.subtask calls, which fold here.
    __device__ bool should_serialize(uint64_t) const { return false; }
};

// Evaluate `func(args...)` inline and return its subtree's reduced value: fold
// the children (via ctx.subtask -> SerialFoldCtx) then combine the body's own
// contribution. The body returns either a bare scalar (its contribution
// directly) or a CudaTuple (wrap(v) leaf -> v; wrap() internal -> nothing).
template<typename E, typename Reducer, typename SCtx, typename R>
__device__ E serial_finish(const SCtx& sctx, const R& r) {
    using RT = std::decay_t<R>;
    if (sctx.killed_) return sctx.acc;
    if constexpr (is_cuda_tuple<RT>::value) {
        if constexpr (RT::size() > 0)
            return fold_combine<Reducer, E>(sctx.acc, static_cast<E>(r.template get<0>()));
        else
            return sctx.acc;
    } else {
        return fold_combine<Reducer, E>(sctx.acc, static_cast<E>(r));
    }
}

template<typename E, typename Reducer, typename F, typename... Args>
__device__ E serial_eval(F func, Args... args) {
    SerialFoldCtx<E, Reducer> sctx;
    auto r = func(sctx, args...);
    return serial_finish<E, Reducer>(sctx, r);
}

template<typename E, typename Reducer, typename Promoter, typename F, typename... Args>
__device__ E serial_eval_promoting(Promoter* promoter, F func, Args... args) {
    SerialFoldCtx<E, Reducer, Promoter> sctx(promoter);
    auto r = func(sctx, args...);
    return serial_finish<E, Reducer>(sctx, r);
}

// Combine a folding recurse node's OWN contribution `r` with the folded subtree
// accumulator `acc` via fold_combine, returning the SAME type as `r` so the
// downstream chain routing is byte-for-byte unchanged. Recurse bodies return
// either a bare scalar (e.g. `uint64_t`) or a CudaTuple (e.g. `wrap(int)`);
// both are handled. A multi-element or empty tuple has no single scalar slot to
// fold into, so it is left untouched (such a shape never reduces meaningfully).
// The folded subtree value alone, as the body's result type (a killed node that
// folded: its children contribute, the node itself does not).
template<typename Reducer, typename E, typename R>
__device__ R fold_acc_as_result(const R& r, E acc) {
    if constexpr (is_cuda_tuple<R>::value) {
        if constexpr (R::size() == 1) {
            using T0 = std::decay_t<decltype(r.template get<0>())>;
            return wrap(static_cast<T0>(acc));
        } else {
            return r;
        }
    } else {
        return static_cast<R>(acc);
    }
}

template<typename Reducer, typename E, typename R>
__device__ R fold_into_result(R r, E acc) {
    if constexpr (is_cuda_tuple<R>::value) {
        if constexpr (R::size() == 1) {
            using T0 = std::decay_t<decltype(r.template get<0>())>;
            return wrap(static_cast<T0>(fold_combine<Reducer, E>(static_cast<E>(r.template get<0>()), acc)));
        } else {
            return r;
        }
    } else {
        return static_cast<R>(fold_combine<Reducer, E>(static_cast<E>(r), acc));
    }
}

} // namespace andes

#endif // ANDES_SERIAL_FOLD_CUH
