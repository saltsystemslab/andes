// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file deadline.cuh
 * @brief andes::deadline — a device-clock (%globaltimer) deadline for long
 * running functors.
 *
 *   // host: arm it relative to the device clock and pass it as an argument
 *   auto dl = andes::deadline::from_now_ms_host(500.0);
 *   ...
 *   // device, inside a long loop:
 *   if (dl.expired()) { ctx.request_stop(); return wrap(); }
 *
 * deadline::none() never expires. A deadline is a plain value (8 bytes), so it
 * travels in flow arguments, frontier entries or device globals. For stopping a
 * whole flow (or a group of flows) at a deadline, prefer
 * stop_source::set_deadline_from_now(), which every operator of the flow --
 * and ctx.stop_requested() inside tasks -- checks for you.
 *
 * andes::time_slice is the per-task budget for cooperative yielding:
 *
 *   andes::time_slice slice(200'000);              // 200 us of this task's time
 *   while (has_work(s)) {
 *       step(s);
 *       if (slice.expired()) { ctx.yield(s); return wrap(); }   // continue later
 *   }
 */
#ifndef ANDES_DEADLINE_CUH
#define ANDES_DEADLINE_CUH

#include <cuda_runtime.h>
#include <cstdint>

namespace andes {

namespace deadline_detail {
template <int = 0>
__global__ void read_globaltimer_kernel(unsigned long long* out) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *out = t;
}
}  // namespace deadline_detail

struct deadline {
    unsigned long long at_ns = 0;   // absolute %globaltimer value; 0 = never

    /// Current device clock (ns; %globaltimer).
    __device__ static unsigned long long now_ns() {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        return t;
    }
    __host__ __device__ static deadline none() { return deadline{0ull}; }
    __host__ __device__ static deadline at(unsigned long long abs_ns) { return deadline{abs_ns}; }
    __device__ static deadline from_now_ns(unsigned long long ns) { return deadline{now_ns() + (ns ? ns : 1ull)}; }
    __device__ static deadline from_now_ms(double ms) {
        return from_now_ns(ms <= 0.0 ? 1ull : (unsigned long long)(ms * 1.0e6));
    }

    /// Host: read the device clock once (a tiny kernel + sync) and arm the
    /// deadline `ms` from now. Use the result as a functor argument.
    __host__ static deadline from_now_ms_host(double ms) {
        unsigned long long* d = nullptr;
        unsigned long long now = 0;
        cudaMalloc(&d, sizeof(*d));
        deadline_detail::read_globaltimer_kernel<><<<1, 1>>>(d);
        cudaMemcpy(&now, d, sizeof(now), cudaMemcpyDeviceToHost);
        cudaFree(d);
        return deadline{now + (ms <= 0.0 ? 1ull : (unsigned long long)(ms * 1.0e6))};
    }

    __host__ __device__ bool is_set() const { return at_ns != 0ull; }
    __device__ bool expired() const { return at_ns != 0ull && now_ns() >= at_ns; }
    /// Nanoseconds left (0 once expired; ~0ull for none()).
    __device__ unsigned long long remaining_ns() const {
        if (at_ns == 0ull) return ~0ull;
        const unsigned long long t = now_ns();
        return t >= at_ns ? 0ull : at_ns - t;
    }
};

/**
 * @brief A per-task time budget, started at construction (device only).
 * expired() reads the clock only every `check_every` calls, so it is cheap in
 * tight loops; pair it with ctx.yield(state...) to work in slices.
 */
struct time_slice {
    unsigned long long end_ns;
    unsigned int check_every;
    unsigned int calls = 0;
    bool done = false;

    __device__ explicit time_slice(unsigned long long budget_ns, unsigned int check_every_n = 1)
        : end_ns(deadline::now_ns() + budget_ns), check_every(check_every_n ? check_every_n : 1u) {}

    __device__ bool expired() {
        if (done) return true;
        if (++calls < check_every) return false;
        calls = 0;
        done = deadline::now_ns() >= end_ns;
        return done;
    }
    /// expired() or a stop request on `ctx`'s flow: the usual "yield now?" test.
    template <typename Ctx>
    __device__ bool should_yield(const Ctx& ctx) { return expired() || ctx.stop_requested(); }
};

}  // namespace andes

#endif  // ANDES_DEADLINE_CUH
