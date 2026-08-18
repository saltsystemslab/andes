// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_OPERATIONS_LOAD_CUH
#define ANDES_OPERATIONS_LOAD_CUH

/**
 * @file load.cuh
 * @brief Device-thread-driven host->device loads that produce result futures.
 *
 * `load_object` / `load_buffer` pull data from device-accessible host memory
 * (pinned+mapped via cudaHostAlloc|cudaHostAllocMapped + cudaHostGetDevicePointer,
 * or managed memory) into device memory using Andes tasks, and hand back a
 * future on the loaded result. Downstream flows tie to the load by taking that
 * future as a `submit()` argument — Andes defers them on-device until the load
 * resolves (Task::ready -> defer -> drain_holder_queue), then runs them with the
 * unwrapped value. No host round-trip: submit the load, submit the dependents,
 * call launch_tasks() once.
 *
 *   // scalar / small object -> future<T> by value
 *   auto v = andes::load_object(exec, mapped_dev_ptr);     // SubmissionHandle<T>
 *   flow(exec).transform(use_v).finalize().submit(v);
 *
 *   // array -> future<T*> on a freshly-allocated device buffer (threads sized to n)
 *   auto loaded = andes::load_buffer(exec, mapped_src, n);  // LoadedBuffer<T>
 *   flow(exec).transform(use_buf).finalize().submit(loaded.future);
 *   exec->launch_tasks();                 // load + dependents drain together
 *   // keep `loaded` alive until after launch_tasks(); it frees the buffer on destruction.
 *
 * IMPORTANT: load_buffer spawns one for_each group of `num_tasks * BLK` threads,
 * whose queue bucket is `next_pow2_bit(num_tasks * BLK)`. The executor must be
 * built with `max_threads_per_task` >= that product (use `1u << 31` for safety),
 * or submit() indexes the queue array out of bounds.
 */

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/core/submission_handle.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/global_allocator.cuh>

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <utility>

namespace andes {

/// Host-side span describing what to fetch (n == 1 ⇒ scalar). The `.load(fn)`
/// flow operator expects `fn` to return one of these.
template <typename T>
struct host_span {
    const T* data;
    uint64_t n;
    using value_type = T;
};

/// Device-resident span handed downstream after a `.load()`. OWNERSHIP: `data`
/// is a global_malloc'd device buffer transferred to the consumer — reclaim it
/// with `andes::global_free(span.data)` on-device once you're done with it.
template <typename T>
struct device_span {
    T*       data;
    uint64_t n;
    using value_type = T;
};

namespace load_detail {

// Seed forwarded to every spawned copy task.
template <typename T>
struct LoadJob {
    const T* src;        // device-accessible source (mapped host / managed)
    T*       dst;        // device destination buffer
    uint64_t n;          // element count
    uint32_t num_tasks;  // for_each grid width
    using elem = T;      // recover the element type from a generic op
};

// for_each over the object size: spawn `num_tasks` copy tasks.
template <typename T>
struct SpawnBySize {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, LoadJob<T> j) const {
        return DIMS<1>(j.num_tasks);
    }
};

// Each task copies its grid-stride slice src->dst, then forwards dst so the
// downstream close() barrier can pick one thread's pointer once all are done.
template <typename T, uint32_t BLK>
struct CopyChunk {
    template <typename Ctx>
    __device__ CudaTuple<T*> operator()(Ctx& ctx, LoadJob<T> j) const {
        auto     team   = ctx.get_block_team();
        uint64_t task   = ctx.get_coords()[0];
        uint64_t gtid   = task * BLK + team.thread_rank();
        uint64_t stride = static_cast<uint64_t>(j.num_tasks) * BLK;
        for (uint64_t i = gtid; i < j.n; i += stride) j.dst[i] = j.src[i];
        return wrap(j.dst);
    }
};

// Re-emit the forwarded pointer so the terminal is a clean transform whose
// finalize_with_result() future carries the loaded device buffer pointer.
template <typename T>
struct EmitPtr {
    template <typename Ctx>
    __device__ CudaTuple<T*> operator()(Ctx& ctx, T* buf) const {
        return wrap(buf);
    }
};

// Single-thread scalar load: dereference the (mapped) pointer passed as the seed.
template <typename T>
struct DerefLoad {
    template <typename Ctx>
    __device__ CudaTuple<T> operator()(Ctx& ctx, const T* p) const {
        return wrap(*p);
    }
};

// Internal block width for the .load() inner copy. The H->D pull is PCIe-bound,
// so per-thread work is flat across a wide range (measured: ~51 GB/s from 1 to
// 1024 uint4/thread on sm_120); 256 is a standard, well-occupied block.
static constexpr uint32_t kLoadBlock = 256u;

// Auto-size the for_each spawn to the span. The plateau is flat, so we just
// need enough threads to saturate PCIe and few enough tasks to avoid spawn
// overhead (which only appears past ~131072 tasks). Target ~8 elems/thread,
// cap num_tasks at 8192 (≤ 2M threads — comfortably on the plateau).
__host__ __device__ inline uint32_t auto_num_tasks(uint64_t n) {
    constexpr uint64_t kPerTask  = kLoadBlock * 8ull;  // ~8 elems/thread
    constexpr uint64_t kMaxTasks = 8192ull;
    uint64_t t = (n + kPerTask - 1) / kPerTask;
    if (t < 1) t = 1;
    if (t > kMaxTasks) t = kMaxTasks;
    return static_cast<uint32_t>(t);
}

// --- Native .load(fn) ops, spliced directly into the caller's chain ---------
// .load(fn) is NOT a nested device_subflow. It expands into the flat for_each
// pull shape in the OUTER flow (one executor dispatch level):
//
//   transform(MakeJob<fn>)  -> for_each(SpawnBySize) -> transform(CopySpan)
//                                                       -> close()
//
// MakeJob runs `fn` to learn the host_span, allocates the device buffer, and
// computes the auto-scaled task count; the for_each does the block-parallel
// copy; close() barriers all copies and forwards the device_span to whatever
// op the caller chained after .load(). No inner device_finalize, no nested
// dispatch, no DeviceFuture — close() is the join. The functors are generic
// over the element type T (recovered from LoadJob<T>::elem) so the flow builder
// needn't know T until the chain runs.
//
// OWNERSHIP: the device_span's buffer is global_malloc'd and handed to the
// consumer; reclaim it with andes::global_free(span.data) on-device when done.

// transform: upstream value -> LoadJob (runs fn, allocs dst, sizes the spawn).
template <typename Fn>
struct MakeJob {
    Fn fn;
    // EXPLICIT trailing return type (not `auto`): the finalize_with_result /
    // reduce type tracer probes callability via decltype(functor(ctx, args)).
    // With `auto`, that forces body instantiation, and a mismatched arg becomes
    // a hard error instead of a clean SFINAE — collapsing the whole trace to
    // void. The trailing type derives T from fn's host_span<T> return purely in
    // the immediate context, so a bad arg degrades gracefully. This is what
    // lets native .load() compose into a result tail (.transform().reduce()
    // .finalize_with_result()), not just fire-and-forget .finalize().
    template <typename Ctx, typename... Args>
    __device__ auto operator()(Ctx& ctx, Args... args) const
        -> CudaTuple<LoadJob<
               typename std::decay_t<decltype(std::declval<const Fn&>()(ctx, args...))>::value_type>> {
        auto s = fn(ctx, args...);                                  // host_span<T>
        using T = typename decltype(s)::value_type;
        T* dst = static_cast<T*>(andes::global_malloc(s.n * sizeof(T)));
        return wrap(LoadJob<T>{s.data, dst, s.n, auto_num_tasks(s.n)});
    }
};

// for_each: size the spawn to the job (generic over LoadJob<T>).
struct SpawnJob {
    template <typename Ctx, typename J>
    __device__ DIMS<1> operator()(Ctx& ctx, J j) const { return DIMS<1>(j.num_tasks); }
};

// transform (block<kLoadBlock>): grid-stride copy this task's slice, emit the
// device_span (generic over LoadJob<T>; T recovered from J::elem).
struct CopyJobSpan {
    // EXPLICIT trailing return type for the same reason as MakeJob: `typename
    // J::elem` in the return type is in the immediate context, so the tracer's
    // callability probe SFINAEs cleanly on a non-LoadJob arg instead of
    // hard-erroring inside an `auto` body.
    template <typename Ctx, typename J>
    __device__ auto operator()(Ctx& ctx, J j) const
        -> CudaTuple<device_span<typename J::elem>> {
        using T = typename J::elem;
        auto     team   = ctx.get_block_team();
        uint64_t gtid   = ctx.get_coords()[0] * kLoadBlock + team.thread_rank();
        uint64_t stride = static_cast<uint64_t>(j.num_tasks) * kLoadBlock;
        for (uint64_t i = gtid; i < j.n; i += stride) j.dst[i] = j.src[i];
        return wrap(device_span<T>{j.dst, j.n});
    }
};

}  // namespace load_detail

// Out-of-line definition of flow<...>::load (declared in flow.cuh). Expands into
// native outer-chain ops (for_each pull + close) — one dispatch level, no nested
// device_subflow. close() forwards the device_span to the caller's next op.
template <typename ExecutorType, typename... Holders>
template <typename Fn>
__host__ __device__ auto flow<ExecutorType, Holders...>::load(Fn func) {
    return this->transform(load_detail::MakeJob<Fn>{func})
        .for_each(load_detail::SpawnJob{})
        .transform(op(load_detail::CopyJobSpan{}).template block<load_detail::kLoadBlock>())
        .close().template block<load_detail::kLoadBlock>();
}

/// Owns a device buffer loaded by load_buffer and the future on its pointer.
/// Frees the buffer (host-side cudaFree) when the last copy is destroyed — keep
/// it alive until after launch_tasks(), when dependent flows have consumed it.
template <typename T>
struct LoadedBuffer {
    SubmissionHandle<T*> future;     ///< pass to a dependent flow's submit()
    std::shared_ptr<T>   storage;    ///< owns dst; cudaFree on last reference

    /// Device pointer to the loaded buffer (valid once launch_tasks completes).
    __host__ T* device_ptr() const { return storage.get(); }
};

/// Load a single object of type T from device-accessible host memory.
/// Returns a future on the loaded value (by value).
template <typename ExecT, typename T>
__host__ SubmissionHandle<T> load_object(ExecT* exec, const T* src) {
    return flow(exec)
        .transform(load_detail::DerefLoad<T>{})
        .finalize_with_result()
        .submit(src);
}

/// Load `n` elements of type T from device-accessible host memory into a freshly
/// allocated device buffer, using a for_each whose thread count is sized to `n`.
/// `num_tasks == 0` picks a default (~one thread per element, capped). Returns a
/// LoadedBuffer<T> that owns the buffer and carries a future on its pointer.
template <uint32_t BLK = 256, typename ExecT, typename T>
__host__ LoadedBuffer<T> load_buffer(ExecT* exec, const T* src, std::size_t n,
                                     uint32_t num_tasks = 0) {
    T* dst = nullptr;
    cudaMalloc(&dst, n * sizeof(T));

    if (num_tasks == 0) {
        uint64_t want = (static_cast<uint64_t>(n) + BLK - 1) / BLK;  // ~1 thread/elem
        if (want < 1) want = 1;
        if (want > 65535ull) want = 65535ull;  // keep the spawn (and its queue bucket) bounded
        num_tasks = static_cast<uint32_t>(want);
    }

    // The for_each spawns num_tasks * BLK threads in one task, whose queue
    // bucket is next_pow2_bit(num_tasks * BLK). If that exceeds the executor's
    // queue array, submit() indexes queues[] out of bounds — silent heap
    // corruption in Release (the device bounds check is ANDES_DEBUG-only).
    // Catch it here with a clear host-side error instead.
    uint64_t spawn_threads = static_cast<uint64_t>(num_tasks) * BLK;
    uint64_t cap = exec->host_max_threads_per_task();
    if (spawn_threads > cap) {
        fprintf(stderr,
                "[andes] load_buffer: the for_each spawn needs %llu threads/task "
                "(num_tasks=%u x BLK=%u) but this executor's max_threads_per_task "
                "is %llu. Rebuild the executor with .max_threads_per_task(>= %llu) "
                "(1u<<31 is always safe); submitting as-is would index the queue "
                "array out of bounds.\n",
                (unsigned long long)spawn_threads, num_tasks, (unsigned)BLK,
                (unsigned long long)cap, (unsigned long long)spawn_threads);
        std::abort();
    }

    load_detail::LoadJob<T> job{src, dst, static_cast<uint64_t>(n), num_tasks};
    auto fut = flow(exec)
                   .for_each(load_detail::SpawnBySize<T>{})
                   .transform(op(load_detail::CopyChunk<T, BLK>{}).template block<BLK>())
                   .close()
                   .transform(load_detail::EmitPtr<T>{})
                   .finalize_with_result()
                   .submit(job);

    return LoadedBuffer<T>{fut, std::shared_ptr<T>(dst, [](T* p) { cudaFree(p); })};
}

}  // namespace andes

#endif  // ANDES_OPERATIONS_LOAD_CUH
