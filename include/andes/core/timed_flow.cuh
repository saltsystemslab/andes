// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file timed_flow.cuh
 * @brief `.with_timer(name)` — host-side cudaEvent timing wrapper for flows.
 *
 * `FinalizedFlow{,WithResult}::with_timer(name)` returns a wrapper whose
 * `.submit(...)` records a start cudaEvent before delegating, and returns a
 * TimedSubmissionHandle. The handle's first `.get()` (or explicit `.stop()`)
 * records the stop event, synchronises, and computes the elapsed time. The
 * timing interval therefore brackets submit→launch_tasks→completion — i.e.
 * the entire device-visible work for that flow.
 *
 * If `name` is non-null, the elapsed time is printed once to stdout in the
 * form "[andes timer] <name>: 4.213 ms" when the timer stops. The numeric
 * value is also exposed via handle.timer_ms() regardless of name.
 */

#pragma once

#include <cstdio>
#include <cuda_runtime.h>
#include <memory>
#include <utility>

namespace andes {

namespace timer_detail {

struct TimerState {
    cudaEvent_t start{};
    cudaEvent_t stop{};
    const char* name = nullptr;
    float elapsed_ms = 0.0f;
    bool stopped = false;

    TimerState() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    ~TimerState() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    TimerState(const TimerState&)            = delete;
    TimerState& operator=(const TimerState&) = delete;
};

inline void stop_timer(TimerState& t) {
    if (t.stopped) return;
    cudaEventRecord(t.stop);
    cudaEventSynchronize(t.stop);
    cudaEventElapsedTime(&t.elapsed_ms, t.start, t.stop);
    if (t.name != nullptr) {
        std::printf("[andes timer] %s: %.3f ms\n", t.name, t.elapsed_ms);
    }
    t.stopped = true;
}

}  // namespace timer_detail

/// Wraps a SubmissionHandle; the first call to .get()/.try_get() stops the
/// timer. Other handle accessors (.is_ready(), .was_skipped()) are forwarded.
template <typename InnerHandle>
class TimedSubmissionHandle {
    InnerHandle inner_;
    std::shared_ptr<timer_detail::TimerState> timer_;

public:
    TimedSubmissionHandle(InnerHandle inner,
                          std::shared_ptr<timer_detail::TimerState> t)
        : inner_(std::move(inner)), timer_(std::move(t)) {}

    auto get() {
        timer_detail::stop_timer(*timer_);
        return inner_.get();
    }

    auto try_get() const {
        // try_get is non-blocking; stop the timer here only if the inner
        // future is already resolved, to keep timer_ms() meaningful.
        if (inner_.is_ready() || inner_.was_skipped()) {
            timer_detail::stop_timer(*timer_);
        }
        return inner_.try_get();
    }

    /// Force the timer to stop now (e.g. user already syncronised manually).
    /// Subsequent calls are no-ops.
    void stop() { timer_detail::stop_timer(*timer_); }

    /// Elapsed time in milliseconds. Returns 0 until the timer has stopped.
    float timer_ms() const { return timer_->elapsed_ms; }

    bool is_ready()    const { return inner_.is_ready(); }
    bool was_skipped() const { return inner_.was_skipped(); }

    /// Access the underlying handle (forwarded for advanced usage like
    /// chaining into another flow's submit() as an input).
    InnerHandle&       inner()       { return inner_; }
    const InnerHandle& inner() const { return inner_; }
};

/// Lightweight wrapper around a FinalizedFlow(WithResult). Created by
/// `.with_timer(name)`. Forwards .submit(...) into the inner finalized flow,
/// records the cudaEvent pair, and returns a TimedSubmissionHandle.
template <typename Inner>
class TimedFinalizedFlow {
    Inner inner_;
    const char* name_;

public:
    TimedFinalizedFlow(Inner inner, const char* name)
        : inner_(std::move(inner)), name_(name) {}

    template <typename... Args>
    auto submit(Args&&... args) {
        auto state = std::make_shared<timer_detail::TimerState>();
        state->name = name_;
        cudaEventRecord(state->start);
        auto h = inner_.submit(std::forward<Args>(args)...);
        return TimedSubmissionHandle<decltype(h)>{std::move(h), std::move(state)};
    }
};

}  // namespace andes
