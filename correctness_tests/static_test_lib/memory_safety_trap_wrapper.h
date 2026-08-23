// SPDX-License-Identifier: BSD-3-Clause
#ifndef MEMORY_SAFETY_TRAP_WRAPPER_H
#define MEMORY_SAFETY_TRAP_WRAPPER_H

// Runner entry point (invoked in a dedicated subprocess by the driver): init the
// allocator, trigger the named memory-safety corruption, and observe whether the
// safety system's device trap fired. `name` is one of:
//   "oob"          — write past an allocation (ANDES_POISON red-zone trap)
//   "double-free"  — free the same pointer twice (ANDES_TRACK_ALLOCS trap)
//   "unknown-free" — free an untracked pointer (ANDES_TRACK_ALLOCS trap)
// Prints a host-side sentinel to stderr: "ANDES_TRAP_FIRED" if the corruption was
// detected (cudaDeviceSynchronize returned an error), or "ANDES_TRAP_MISSED" if
// it went undetected. Returns 42 (fired) / 0 (missed) / 2 (bad name). Runs in its
// own process because a device trap poisons the CUDA context for the process.
int memsafe_run_trap(const char* name);

// Compile-time flag reporters (compiled in the wrapper TU, which sees the andes
// interface defines).
int memsafe_trap_poison_enabled();
int memsafe_trap_track_enabled();

// Always-run GPU touch: launches a no-op kernel + syncs so the driver process
// makes at least one instrumented CUDA API call. Without it, the driver (whose
// trap scenarios run in re-exec'd children, and whose tests all skip in the
// default build) makes zero CUDA calls, and compute-sanitizer then exits
// non-zero ("Target application terminated before first instrumented API call"),
// which run_tests.sh reads as a suite failure. Returns 0. Mirrors autotune_tests'
// AutotuneSanitizer.Touch.
int memsafe_sanitizer_touch();

#endif  // MEMORY_SAFETY_TRAP_WRAPPER_H
