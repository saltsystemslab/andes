// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file runtime.cuh
 * @brief andes::runtime — one object that sets up all of Andes' device memory:
 *        the executor (task pool + queues) and the device allocator (Gallatin),
 *        sized from ONE memory budget.
 *
 *   andes::runtime rt;                                   // budget auto-sized to the GPU
 *   auto f = flow(rt).for_each(...).transform(...).close().finalize();
 *   f.submit(x);
 *   rt.launch_tasks();
 *
 *   andes::runtime rt(andes::runtime_config{}
 *                         .memory(30ULL << 30)            // total device budget for Andes
 *                         .max_threads_per_task(1u << 30));
 *
 *   andes::basic_runtime<andes::Executor<andes::GpuTaskBase*, 256>> rt2(cfg);   // other executor type
 *
 * Construction order is fixed internally: the executor is built first (its
 * construction makes no device-allocator calls), its exact footprint is read
 * back, and the allocator gets the rest of the budget. So the executor can never
 * be starved by the allocator, and there is no init-order to get wrong.
 *
 * Teardown (destructor): executors LIFO, then the allocator.
 *
 * The lower-level pieces (scoped_runtime, Executor::builder(), init_global_allocator)
 * keep working unchanged; this is the recommended entry point.
 */

#ifndef ANDES_RUNTIME_CUH
#define ANDES_RUNTIME_CUH

#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace andes {

/// Settings for andes::runtime. Every setter returns *this so they chain.
/// Unset fields keep the Executor::Builder defaults.
struct runtime_config {
    /// Total device memory Andes may use: executor + allocator pool. 0 (default)
    /// auto-sizes the allocator to the GPU's free memory after the executor is
    /// built (see autosize_pool_bytes()).
    __host__ runtime_config& memory(uint64_t bytes)              { memory_ = bytes; allocator_memory_ = 0; return *this; }
    /// Size the allocator pool exactly instead (the executor comes on top).
    /// For code tuned against a specific pool size; memory() is preferred.
    __host__ runtime_config& allocator_memory(uint64_t bytes)    { allocator_memory_ = bytes; memory_ = 0; return *this; }
    /// Largest task size (threads/task), a power of 2. Sets the queue-bucket count.
    __host__ runtime_config& max_threads_per_task(uint32_t n)    { max_threads_ = n; return *this; }
    /// Per-size-bucket queue ring depth.
    __host__ runtime_config& tasks_per_queue(uint32_t n)         { tasks_per_queue_ = n; return *this; }
    /// Total task slots in the executor pool (split into blocks of slots_per_block).
    __host__ runtime_config& pool_capacity(uint64_t n)           { pool_capacity_ = n; pool_blocks_ = 0; return *this; }
    /// Executor pool block count (alternative to pool_capacity; last call wins).
    __host__ runtime_config& pool_blocks(uint64_t n)             { pool_blocks_ = n; pool_capacity_ = 0; return *this; }
    __host__ runtime_config& slots_per_block(uint64_t n)         { slots_per_block_ = n; return *this; }
    /// Per-block shared-memory budget for task kernels.
    __host__ runtime_config& smem_bytes(uint32_t n)              { smem_bytes_ = n; return *this; }
    __host__ runtime_config& seed(uint64_t s)                    { seed_ = s; return *this; }
    __host__ runtime_config& print_info(bool on = true)          { print_info_ = on; return *this; }

    template <typename Builder>
    __host__ void apply_to(Builder& b) const {
        if (max_threads_)     b.max_threads_per_task(max_threads_);
        if (tasks_per_queue_) b.tasks_per_queue(tasks_per_queue_);
        if (slots_per_block_) b.slots_per_block(slots_per_block_);
        if (pool_capacity_)   b.pool_capacity(pool_capacity_);
        if (pool_blocks_)     b.pool_blocks(pool_blocks_);
        if (smem_bytes_)      b.smem_bytes(smem_bytes_);
    }

    uint64_t memory_          = 0;
    uint64_t allocator_memory_ = 0;
    uint32_t max_threads_     = 0;
    uint32_t tasks_per_queue_ = 0;
    uint64_t pool_capacity_   = 0;
    uint64_t pool_blocks_     = 0;
    uint64_t slots_per_block_ = 0;
    uint32_t smem_bytes_      = 0;
    uint64_t seed_            = 42;
    bool     print_info_      = false;
};

template <typename ExecT = Executor<>>
class basic_runtime {
public:
    using executor_type = ExecT;

    __host__ explicit basic_runtime(const runtime_config& cfg = {}) : scope_(defer_allocator) {
        size_t free_before = 0, free_after = 0, total = 0;
        cudaMemGetInfo(&free_before, &total);
        exec_ = build_executor<ExecT>(cfg);
        cudaMemGetInfo(&free_after, &total);
        executor_bytes_ = free_before > free_after ? (uint64_t)(free_before - free_after) : 0;

        if (cfg.allocator_memory_ != 0) {
            pool_bytes_ = cfg.allocator_memory_;
        } else if (cfg.memory_ == 0) {
            pool_bytes_ = autosize_pool_bytes();        // reads free memory: executor already excluded
        } else if (cfg.memory_ > executor_bytes_ + ANDES_MIN_POOL_BYTES) {
            pool_bytes_ = cfg.memory_ - executor_bytes_;
        } else {
            fail("memory budget of " + std::to_string(cfg.memory_ >> 20) + " MiB is too small: the executor uses " +
                 std::to_string(executor_bytes_ >> 20) + " MiB and the allocator needs at least " +
                 std::to_string(ANDES_MIN_POOL_BYTES >> 20) + " MiB. Raise runtime_config::memory() or shrink the executor.");
        }
        scope_.init_allocator(pool_bytes_, cfg.seed_, cfg.print_info_);
        if (cfg.print_info_)
            printf("[andes] runtime: executor %llu MiB + allocator %llu MiB\n",
                   (unsigned long long)(executor_bytes_ >> 20), (unsigned long long)(pool_bytes_ >> 20));
    }

    basic_runtime(const basic_runtime&)            = delete;
    basic_runtime& operator=(const basic_runtime&) = delete;
    basic_runtime(basic_runtime&&)                 = delete;
    basic_runtime& operator=(basic_runtime&&)      = delete;

    /// The runtime's executor (device-resident; pass it wherever an Executor* is expected).
    __host__ ExecT* executor() const { return exec_; }

    /// Run every submitted flow to completion (same as executor()->launch_tasks()).
    __host__ void launch_tasks() const { exec_->launch_tasks(); }

    /// Build an additional executor, freed with the runtime. Its memory comes out
    /// of the GPU's remaining free memory, outside the budget.
    template <typename E = ExecT>
    __host__ E* make_executor(const runtime_config& cfg = {}) { return build_executor<E>(cfg); }

    /// Bytes taken by the runtime's executor / given to the allocator pool.
    __host__ uint64_t executor_bytes()  const { return executor_bytes_; }
    __host__ uint64_t allocator_bytes() const { return pool_bytes_; }

private:
    template <typename E>
    __host__ static E* build_executor(const runtime_config& cfg) {
        auto b = E::builder();
        cfg.apply_to(b);
        E* e = b.build();                                    // registers with the active scope
        if (e == nullptr) fail("executor construction failed (see the message above)");
        return e;
    }

    [[noreturn]] __host__ static void fail(const std::string& why) {
        fprintf(stderr, "[andes] ERROR: %s\n", why.c_str());
        throw std::runtime_error("andes::runtime: " + why);
    }

    scoped_runtime scope_;        // destroyed last: frees executors (LIFO), then the allocator
    ExecT*   exec_           = nullptr;
    uint64_t executor_bytes_ = 0;
    uint64_t pool_bytes_     = 0;
};

using runtime = basic_runtime<>;

} // namespace andes

#endif // ANDES_RUNTIME_CUH
