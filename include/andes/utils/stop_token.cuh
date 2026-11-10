// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file stop_token.cuh
 * @brief Hierarchical cooperative stop scopes (stop_source / stop_token) with
 * device-clock deadlines, for long-running flows that may need to end early.
 *
 * A stop_source owns a small device-resident state: a stop flag, an optional
 * %globaltimer deadline and a parent pointer. Sources form a tree
 * (`src.child()`): a node is stopped once it, or any ancestor, is stopped or
 * past its deadline. So one request can end a single flow, a group, or
 * everything, and every level can carry its own time budget.
 *
 * Attach a source to a finalized flow with `flow.set_stop_token(src)`. The flow
 * passes its token on to the subflows and while bodies it launches (unless they
 * were given their own), and device subflows submitted with `submit_from(ctx,
 * ...)` inherit it too. The flow's operators react:
 *
 *   - frontier: a round that starts after the stop runs no entries; the
 *     controller frees the buffers instead of relaunching;
 *   - wave: no further waves are issued; issued phases skip their work;
 *   - recurse: queued recursive tasks skip the functor (as if killed);
 *
 * and any functor can observe the stop inside a task: `ctx.stop_requested()`,
 * `ctx.stop_reason()`, or a time-sliced loop with andes::time_slice, ending in
 * `ctx.yield(state...)` (frontier / recurse), which reschedules the task to
 * continue later -- or ends it when a stop is pending.
 *
 * Stopping is cooperative: running work finishes its current entry, phase or
 * slice. Results produced before the stop stay valid.
 */
#ifndef ANDES_STOP_TOKEN_CUH
#define ANDES_STOP_TOKEN_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>

namespace andes {

/// Why a scope stopped.
enum class stop_reason : unsigned int {
    none = 0,
    requested = 1,   ///< request_stop() on this source
    deadline = 2,    ///< this source's deadline passed
    ancestor = 3,    ///< an ancestor scope stopped (see the ancestor for its reason)
};

/// Device-resident state of one stop scope.
struct stop_state {
    unsigned int flag;               ///< != 0: stopped
    unsigned int reason;             ///< stop_reason
    unsigned long long deadline_ns;  ///< absolute %globaltimer value, 0 = none
    stop_state* parent;              ///< enclosing scope, nullptr at the root
    unsigned long long skipped;      ///< work items the operators skipped after the stop
};

static constexpr int STOP_MAX_DEPTH = 16;

namespace stop_detail {
__device__ __forceinline__ unsigned long long globaltimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void mark(stop_state* s, stop_reason r) {
    if (atomicCAS(&s->flag, 0u, 1u) == 0u) s->reason = (unsigned int)r;
}

/// Slow part of the poll: walk the ancestors and read the clock. Out of line
/// so the inline poll in hot kernels stays a couple of loads.
template <int = 0>
__device__ __noinline__ bool is_stopped_slow(stop_state* s) {
    stop_state* p = s;
    unsigned long long now = 0;
    for (int d = 0; p != nullptr && d < STOP_MAX_DEPTH; ++d) {
        if (*reinterpret_cast<volatile unsigned int*>(&p->flag) != 0u) {
            if (p != s) mark(s, stop_reason::ancestor);
            return true;
        }
        const unsigned long long dl = *reinterpret_cast<volatile unsigned long long*>(&p->deadline_ns);
        if (dl != 0ull) {
            if (now == 0ull) now = globaltimer_ns();
            if (now >= dl) {
                mark(p, stop_reason::deadline);
                if (p != s) mark(s, stop_reason::ancestor);
                return true;
            }
        }
        p = *reinterpret_cast<stop_state* volatile*>(&p->parent);
    }
    return false;
}

/// The poll every operator and ctx.stop_requested() use. Inline: no token ->
/// false; flag set -> true; no deadline and no parent -> false. Otherwise the
/// out-of-line walk (ancestors, clock). Latches an ancestor/deadline stop into
/// `s` so later polls stop at the first load.
__device__ __forceinline__ bool is_stopped(stop_state* s) {
    if (s == nullptr) return false;
    if (*reinterpret_cast<volatile unsigned int*>(&s->flag) != 0u) return true;
    if (s->parent == nullptr && *reinterpret_cast<volatile unsigned long long*>(&s->deadline_ns) == 0ull) return false;
    return is_stopped_slow(s);
}

__device__ __forceinline__ void request(stop_state* s) {
    if (s != nullptr) mark(s, stop_reason::requested);
}

/// Operators record the work they skip because of a stop.
__device__ __forceinline__ void note_skipped(stop_state* s, unsigned long long n) {
    if (s != nullptr && n != 0ull) atomicAdd(&s->skipped, n);
}

/// The effective stop state of a flow's TaskPath, or nullptr for path types
/// without one (test stubs). Detected structurally so operator headers need not
/// see TaskPathBase.
template <class T, class = void> struct has_stop_member : std::false_type {};
template <class T> struct has_stop_member<T, std::void_t<decltype(std::declval<T&>().stop_)>> : std::true_type {};
template <class TP>
__device__ __forceinline__ stop_state* task_path_stop(TP* tp) {
    if constexpr (has_stop_member<TP>::value) return tp != nullptr ? tp->stop_ : nullptr;
    else { (void)tp; return nullptr; }
}

template <int = 0>
__global__ void set_deadline_kernel(stop_state* s, unsigned long long delta_ns) {
    s->deadline_ns = globaltimer_ns() + delta_ns;
}
}  // namespace stop_detail

/**
 * @brief A read-and-request view of a stop scope. 8 bytes, trivially copyable:
 * pass it in flow arguments, frontier entries or device globals.
 */
class stop_token {
public:
    stop_state* state = nullptr;
    stop_token() = default;
    __host__ __device__ explicit stop_token(stop_state* s) : state(s) {}
    __host__ __device__ explicit operator bool() const { return state != nullptr; }

    /// Device: true once this scope or an ancestor stopped or passed its deadline.
    __device__ bool stop_requested() const { return stop_detail::is_stopped(state); }
    /// Device: stop this scope (and with it every descendant scope).
    __device__ void request_stop() const { stop_detail::request(state); }
    __device__ stop_reason reason() const {
        return state ? (stop_reason)(*reinterpret_cast<volatile unsigned int*>(&state->reason)) : stop_reason::none;
    }
};

/**
 * @brief Host handle that owns a stop scope (its device state). Copies refer
 * to the same scope; destroy() frees it (children first).
 */
class stop_source {
public:
    stop_state* state = nullptr;

    stop_source() = default;
    __host__ __device__ explicit stop_source(stop_state* s) : state(s) {}

    /// A new root scope.
    __host__ static stop_source create() { return make(nullptr); }
    /// A new scope nested in this one: it stops when this one does.
    __host__ stop_source child() const { return make(state); }

    __host__ __device__ stop_token token() const { return stop_token{state}; }
    __host__ __device__ explicit operator bool() const { return state != nullptr; }

    /// Free the device state. No flow may still use it, nor any child scope.
    __host__ void destroy() {
        if (state) cudaFree(state);
        state = nullptr;
    }

    /// Clear the flag, reason, deadline and skip count (the parent link stays).
    /// Ordered on the default stream: call it between runs.
    __host__ void reset() const {
        if (!state) return;
        cudaMemset(state, 0, 2 * sizeof(unsigned int) + sizeof(unsigned long long));
        cudaMemset(&state->skipped, 0, sizeof(unsigned long long));
    }

    /// Arm (or move) this scope's deadline `ms` milliseconds from now, on the
    /// device clock. Ordered on the default stream, so call it before launch.
    __host__ void set_deadline_from_now(double ms) const {
        if (!state) return;
        const unsigned long long delta = ms <= 0.0 ? 1ull : (unsigned long long)(ms * 1.0e6);
        stop_detail::set_deadline_kernel<><<<1, 1>>>(state, delta);
    }

    /// Device: stop this scope. Host: stop a running flow — the write goes
    /// through a non-blocking stream, so it is not queued behind the flow.
    __host__ __device__ void request_stop() const {
#ifdef __CUDA_ARCH__
        stop_detail::request(state);
#else
        if (!state) return;
        static cudaStream_t s = nullptr;
        if (s == nullptr) cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        static const unsigned int flag_reason[2] = {1u, (unsigned int)stop_reason::requested};
        cudaMemcpyAsync(state, flag_reason, sizeof(flag_reason), cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);
#endif
    }

    /// Device: poll (same as token().stop_requested()).
    __device__ bool stop_requested() const { return stop_detail::is_stopped(state); }

    /// Host: whether this scope has stopped (its own latched flag; a scope that
    /// stopped only through an ancestor is latched the first time a device poll
    /// sees it). Synchronizes with the default stream.
    __host__ bool stopped(stop_reason* reason = nullptr, unsigned long long* skipped = nullptr) const {
        if (!state) return false;
        stop_state h{};
        cudaMemcpy(&h, state, sizeof(h), cudaMemcpyDeviceToHost);
        if (reason) *reason = (stop_reason)h.reason;
        if (skipped) *skipped = h.skipped;
        return h.flag != 0u;
    }

private:
    __host__ static stop_source make(stop_state* parent) {
        stop_state* s = nullptr;
        if (cudaMalloc(&s, sizeof(stop_state)) != cudaSuccess) {
            printf("andes::stop_source: cudaMalloc failed\n");
            return stop_source{};
        }
        const stop_state init{0u, 0u, 0ull, parent, 0ull};
        cudaMemcpy(s, &init, sizeof(init), cudaMemcpyHostToDevice);
        return stop_source{s};
    }
};

}  // namespace andes

#endif  // ANDES_STOP_TOKEN_CUH
