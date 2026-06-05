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
#include <memory>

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

// Inner load flow ops for .load(fn): a for_each whose width is sized to the
// span, each task grid-stride copies its slice and forwards the device_span;
// close() barriers all tasks and forwards one thread's value.
template <typename T>
struct CopySpan {
    template <typename Ctx>
    __device__ CudaTuple<device_span<T>> operator()(Ctx& ctx, LoadJob<T> j) const {
        auto     team   = ctx.get_block_team();
        uint64_t gtid   = ctx.get_coords()[0] * kLoadBlock + team.thread_rank();
        uint64_t stride = static_cast<uint64_t>(j.num_tasks) * kLoadBlock;
        for (uint64_t i = gtid; i < j.n; i += stride) j.dst[i] = j.src[i];
        return wrap(device_span<T>{j.dst, j.n});
    }
};

template <typename T>
struct IdSpan {
    template <typename Ctx>
    __device__ CudaTuple<device_span<T>> operator()(Ctx& ctx, device_span<T> s) const {
        return wrap(s);
    }
};

// The device_subflow functor that flow::load() generates. Runs `fn` to learn
// the host_span to fetch, allocates a device buffer, and submits an inner
// for_each-parallel copy flow (thread count auto-scaled to the span) whose
// future the next op defers on. Returns DeviceFuture<device_span<T>>*.
//
// OWNERSHIP: the device buffer (device_span<T>::data) is global_malloc'd and
// handed off to the downstream chain via the device_span. It is the consumer's
// responsibility to reclaim it — call andes::global_free(span.data) on-device
// once the loaded data is no longer needed (typically in the op that consumes
// it). .load() deliberately does NOT auto-free: the buffer's lifetime is
// downstream/device-side and data-dependent, and there is no host handle to
// RAII it against.
template <typename ExecT, typename Fn>
struct LoadAdapter {
    ExecT* exec;
    Fn     fn;

    template <typename Ctx, typename... Args>
    __device__ auto operator()(Ctx& ctx, Args... args) const
        -> DeviceFuture<device_span<typename decltype(fn(ctx, args...))::value_type>>* {
        using T = typename decltype(fn(ctx, args...))::value_type;
        host_span<T> s = fn(ctx, args...);
        T* dst = static_cast<T*>(andes::global_malloc(s.n * sizeof(T)));
        uint32_t num_tasks = auto_num_tasks(s.n);

        auto f = flow(exec)
                     .for_each(SpawnBySize<T>{})
                     .transform(op(CopySpan<T>{}).template block<kLoadBlock>())
                     .close()
                     .transform(IdSpan<T>{});
        auto  fin = f.device_finalize();
        auto* fut = decltype(fin)::template make_future<device_span<T>>();
        fin.submit_with_future(ctx.round, fut, LoadJob<T>{s.data, dst, s.n, num_tasks});
        return fut;
    }
};

}  // namespace load_detail

// Out-of-line definition of flow<...>::load (declared in flow.cuh). Wraps `func`
// in a LoadAdapter and delegates to the existing device_subflow append.
template <typename ExecutorType, typename... Holders>
template <typename Fn>
__host__ __device__ auto flow<ExecutorType, Holders...>::load(Fn func) {
    return this->device_subflow(
        load_detail::LoadAdapter<ExecutorType, Fn>{this->get_executor(), func});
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
