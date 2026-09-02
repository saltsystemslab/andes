// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_DEBUG_TRAP_WRAPPER_H
#define ANDES_DEBUG_TRAP_WRAPPER_H

// Runner entry point (invoked in a dedicated subprocess by the driver): trigger
// the named ANDES_DEBUG safety check and observe whether it fired. Each check is
// either a host-side ANDES_HOST_CHECK (aborts the process) or a device-side
// ANDES_CHECK (device_trap poisons the CUDA context), so it can't be tested
// in-process. `name` is one of:
//   "config-slots-zero"    — Executor with slots_per_block == 0 (host check)
//   "config-nqueues-zero"  — Executor with n_queues == 0        (host check)
//   "config-pool-zero"     — Executor with pool_blocks == 0     (host check)
//   "max-threads-nonpow2"  — max_threads_per_task(non-pow2)     (host check)
// Both ANDES_CHECK and ANDES_HOST_CHECK print "[andes] check failed" before
// trapping/aborting; a device trap additionally yields "ANDES_TRAP_FIRED" after
// cudaDeviceSynchronize. Prints "ANDES_TRAP_MISSED" if the check did NOT fire.
// Runs in its own process because a trap poisons the process/CUDA context.
int andes_debug_run_trap(const char* name);

// 1 iff this wrapper TU was compiled with -DANDES_DEBUG (checks are active).
int andes_debug_trap_enabled();

// Always-run GPU touch so the driver process makes one instrumented CUDA call
// (keeps compute-sanitizer's gate green — see memory_safety_trap_wrapper.h).
int andes_debug_sanitizer_touch();

#endif  // ANDES_DEBUG_TRAP_WRAPPER_H
