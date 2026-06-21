#pragma once
// ---------------------------------------------------------------------------
// Selects the executor backend for the Flow-front-end correctness tests.
//
// Default: the bulk-synchronous Executor (today's behavior). Building a test
// target with -DANDES_TEST_WS_BACKEND flips it to the persistent-megakernel
// WorkStealingExecutor, so the SAME test source runs the SAME flows on the WS
// backend — letting us swap tests one at a time and compare correctness + perf
// against the bulk-sync baseline.
//
// Both executors default to block size 256, so `TestExecutor` is a drop-in type
// substitution; the WS executor also provides a bulk-sync-shaped
// generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block)
// compat overload so wrapper call sites compile unchanged.
// ---------------------------------------------------------------------------
#include <andes/core/task_executor.cuh>          // andes::Executor (always; header-only)
#ifdef ANDES_TEST_WS_BACKEND
#include <andes/core/work_stealing_executor.cuh>  // andes::WorkStealingExecutor
#endif

namespace andes_test {
#ifdef ANDES_TEST_WS_BACKEND
  template <uint32_t BS = 256>
  using TestExecutorT = andes::WorkStealingExecutor<andes::GpuTaskBase*, BS>;
#else
  template <uint32_t BS = 256>
  using TestExecutorT = andes::Executor<andes::GpuTaskBase*, BS>;
#endif
}  // namespace andes_test

// Default-block-size alias used by the wrappers (replaces their hardcoded
// `using TestExecutor = andes::Executor<andes::GpuTaskBase*>;`).
using TestExecutor = andes_test::TestExecutorT<256>;
