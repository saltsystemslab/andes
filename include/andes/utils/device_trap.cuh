// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_DEVICE_TRAP_CUH
#define ANDES_DEVICE_TRAP_CUH

// Canonical device-side abort.
//
// A bare `asm volatile("trap;")` (or `__trap()`) is OPAQUE to the optimizer: it
// cannot tell that control never continues past it, so it keeps post-trap state
// live and — for an out-of-line reporter — gives every caller an ABI stack frame
// plus caller-saved register discipline around the (cold) trap call. That
// discipline is real register pressure on the hot path: marking the smem
// allocator's failure reporter [[noreturn]] dropped the SSB block-close kernel
// from 32 to 24 registers (see andes_database/TYPED_RUN_KERNEL_OPT.md).
//
// device_trap() makes the termination explicit — [[noreturn]] + a trailing
// __builtin_unreachable() — so the compiler treats every call site as a
// control-flow terminator and keeps nothing live for the impossible fall-through.
// Use it instead of a raw trap at every unconditional-abort site (poison checks,
// alloc-tracker double-free, andes_assert failure, smem over-capacity, ...).
//
// Dependency-free (only the CUDA intrinsic) so the lowest-level headers
// (global_allocator, alloc_tracker) can include it without a cycle.

#include <cuda_runtime.h>

namespace andes {

[[noreturn]] __device__ __forceinline__ void device_trap() {
    __trap();
    __builtin_unreachable();
}

}  // namespace andes

#endif  // ANDES_DEVICE_TRAP_CUH
