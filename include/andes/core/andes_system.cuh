#pragma once

#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>

namespace andes {

/**
 * Configuration parameters for booting an Andes system.
 *
 * Defaults are tuned for H200-class GPUs with large workloads.
 * Adjust based on available device memory and expected task volume.
 *
 * GPU memory consumed at boot (approximate defaults):
 *   - Gallatin pool:    8 GB  (gallatin_bytes)
 *   - Task queue pool:  2 GB  (blocks_in_pool * slots_per_block * 8 bytes)
 *   - Queue metadata: ~72 MB  (n_queues × queue structs)
 */
struct AndesParams {
    // Gallatin device allocator size in bytes. Tasks and internal structures
    // are allocated from this pool at runtime.
    uint64_t gallatin_bytes  = 8ULL * 1024 * 1024 * 1024;

    // RNG seed for Gallatin initialization.
    uint64_t seed            = 42;

    // Number of sub-queues per MultiQueue. More queues = finer-grained
    // parallelism; each doubles the threads-per-task of the previous.
    uint32_t n_queues        = 32;

    // Per-queue task capacity (ring-buffer semantics; tasks may reuse slots
    // after completion). Effectively unbounded for typical workloads.
    uint64_t tasks_per_queue = 1'000'000'000ULL;

    // Number of pool blocks. Controls maximum number of concurrent in-flight
    // task batches. blocks_in_pool * slots_per_block gives total concurrent
    // task slot capacity.
    uint64_t blocks_in_pool  = 16384;

    // Slots per pool block. Each slot holds one task pointer (8 bytes).
    uint64_t slots_per_block = 16384;

    // Shared memory per executor block in bytes.
    uint32_t smem_bytes      = EXECUTOR_SMEM_SIZE_DEFAULT;
};

/**
 * RAII wrapper that boots and tears down a complete Andes runtime.
 *
 * Initializes the global Gallatin allocator and the Executor on construction;
 * frees both on destruction. Non-copyable and non-movable — intended to live
 * on the stack or as a member of a long-lived owner.
 *
 * Usage:
 *
 *   using MyExecutor = andes::Executor<MyTask*, andes::TestContext>;
 *
 *   AndesSystem<MyExecutor> sys;                 // boot with defaults
 *   AndesSystem<MyExecutor> sys{custom_params};  // boot with custom params
 *
 *   sys.executor->launch_tasks();                // use the executor
 *   // sys destructor handles cleanup automatically
 */
template <typename ExecutorType>
struct AndesSystem {

    ExecutorType* executor;

    explicit AndesSystem(AndesParams params = {}) {
        init_global_allocator(params.gallatin_bytes, params.seed);
        executor = ExecutorType::generate_on_device(
            params.n_queues,
            params.tasks_per_queue,
            params.blocks_in_pool,
            params.slots_per_block,
            params.smem_bytes
        );
    }

    ~AndesSystem() {
        ExecutorType::free_on_device(executor);
        free_global_allocator();
    }

    AndesSystem(const AndesSystem&)            = delete;
    AndesSystem& operator=(const AndesSystem&) = delete;
    AndesSystem(AndesSystem&&)                 = delete;
    AndesSystem& operator=(AndesSystem&&)      = delete;
};

} // namespace andes
