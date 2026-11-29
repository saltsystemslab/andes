// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file andes_assert.cuh
 * @brief Lightweight device-side assertion system
 *
 * andes_assert(cond, args...) under ANDES_DEBUG: when `cond` is false, print
 * the formatted message and trap. The message is built in a gpustr
 * fixed_string on the failing thread's stack — no allocation — so an assertion
 * about allocator state (or an exhausted pool) can still report itself. The
 * formatting is out of line, so assertion sites don't grow their callers' stacks.
 * Arguments are anything gpustr formats: C strings, any integer type (signed
 * values print correctly), enums, floats, bool, char, pointers (hex),
 * str_view / fixed_string / andes::string.
 */

#ifndef ANDES_ASSERT_CUH
#define ANDES_ASSERT_CUH

#include <andes/utils/device_trap.cuh>
// Not needed here any more, but kept: code that includes andes_assert.cuh has
// historically received global_malloc/global_free through it.
#include <andes/utils/global_allocator.cuh>
#include <gpustr/fixed_string.hpp>

namespace andes {

/// Longest assertion message printed; longer ones are cut and marked. Kept
/// small: the buffer lives on the failing thread's stack (1 KiB by default).
inline constexpr uint32_t kAssertMessageMax = 384;

namespace detail {

// The failure path is out of line so the message buffer is only in *this*
// function's frame: inlined into every assertion site it would grow each
// caller's stack frame by the buffer size, even when no assertion fires.
template <typename... Args>
__device__ __noinline__ void andes_assertion_failed(const Args&... all_args) {
    gpustr::fixed_string<kAssertMessageMax> msg;
    msg.append(all_args...);
    printf("%s%s\n", msg.c_str(), msg.truncated() ? " ...(message truncated)" : "");
    andes::device_trap();
}

} // namespace detail

template <typename... Args>
__device__ __forceinline__ void print_andes_assertion(bool assertion, const Args&... all_args) {
    if (assertion) return;
    detail::andes_assertion_failed(all_args...);
}

} // namespace andes

// Single macro, single switch. ANDES_DEBUG=ON (CMake flag) compiles the
// check + diagnostic; otherwise it expands to (void)0 so the optimizer
// elides the predicate, the message build, and the trap entirely. Use
// liberally for invariants that should hold by construction — the goal
// in Release is to vanish, not to defensively guard.
#ifdef ANDES_DEBUG
#define andes_assert(BOOL_FLAG, ...) \
    andes::print_andes_assertion(BOOL_FLAG, "\033[1;31mAssertion failed in file ", \
                                 __FILE__, " at line ", __LINE__, ": ", \
                                 __VA_ARGS__, "\033[0m")
#else
#define andes_assert(BOOL_FLAG, ...) ((void)0)
#endif

#endif // ANDES_ASSERT_CUH
