// Compile-only check for the work-stealing Phase 0 seam + skeleton.
//
// Including these headers:
//   1. compiles the WorkStealingExecutor<> skeleton + ChaseLevDeque /
//      EpochRetireList / ws_megakernel stubs, and
//   2. fires the namespace-scope static_assert(ExecutorBackend<
//      WorkStealingExecutor<>>) — i.e. confirms the skeleton already models the
//      same backend concept the bulk-sync Executor does.
//
// This is NOT a functional test: the executor is a Phase-2 skeleton. It exists
// so the seam/skeleton stay compilable as the design lands incrementally.
#include <andes/core/work_stealing_executor.cuh>
#include <andes/core/intra_round_steal.cuh>

int main() { return 0; }
