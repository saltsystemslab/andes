// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file group_stash.cuh
 * @brief Chaining whole-group primitives: the buffer between two groups.
 *
 * `.scan()`, `.sort()`, `.top_k()`, `.sort_comparator()` and `.reduce_by_key()`
 * each run as one kernel family over the logical tasks of the enclosing
 * `for_each`, and their stages after them run once per output element. To put a
 * second primitive (or any other non-transform / filter op) after those stages,
 * the flow builder splits the group:
 *
 *     ... PRIMITIVE [T|F]*  stash_put  CLOSE  FOR_EACH(stash_spawn)  FILTER(stash_live)  TRANSFORM(stash_get)  NEXT ...
 *
 * stash_put writes each element at its output index (`ctx.get_task_id()`: the
 * sorted position, dense key index or logical index) into a buffer sized to the
 * group's logical tasks; the close forwards the buffer handle; the next group
 * fans out over the slots and reloads the elements, so NEXT sees exactly the
 * element stream the stages before it produced, in output order.
 *
 * The buffer is allocated by the thread that launches the primitive's kernel
 * (`stash_prepare`, before the launch: no allocator in the kernels), and goes to
 * the framework registry, which frees it at the start of the next
 * `launch_tasks()`. Each slot carries the launch's 64-bit tag; a slot whose tag
 * does not match was never written (a filtered-out element) and stash_live
 * drops it (stale memory matches with probability ~2^-64).
 */
#ifndef ANDES_GROUP_STASH_CUH
#define ANDES_GROUP_STASH_CUH

#include <cstdint>
#include <type_traits>
#include <andes/utils/tuple.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/framework_registry.cuh>

namespace andes {
namespace detail {

struct stash_header {
    unsigned long long tag;     // this launch's slot tag
    unsigned long long count;   // highest written output index + 1
    unsigned long long cap;     // slots
    unsigned int rec_bytes;     // sizeof(stash_record<E>) (ANDES_DEBUG check)
    unsigned int pad;
};

template<typename E>
struct stash_record {
    E e;
    unsigned long long tag;
};

__host__ __device__ inline uint64_t stash_align16(uint64_t b) { return (b + 15) & ~15ull; }

template<typename E>
__device__ inline stash_record<E>* stash_records(stash_header* h) {
    return reinterpret_cast<stash_record<E>*>(reinterpret_cast<char*>(h) + stash_align16(sizeof(stash_header)));
}

static __device__ unsigned long long andes_stash_seq = 0;

/// Handle forwarded through the close: E is the element tuple (CudaTuple).
template<typename E>
struct stash_handle {
    stash_header* h;
};

template<typename T> struct is_stash_put : std::false_type {};

template<typename P> struct stash_elem_of;
template<typename... T> struct stash_elem_of<ArgPack<T...>> { using type = CudaTuple<std::decay_t<T>...>; };

/// Writes the element at its output index. `h` is set per launch by stash_prepare.
struct stash_put {
    stash_header* h = nullptr;

    template<typename Ctx, typename... A>
    __device__ auto operator()(Ctx& ctx, A... a) const -> CudaTuple<stash_handle<CudaTuple<std::decay_t<A>...>>> {
        using E = CudaTuple<std::decay_t<A>...>;
        using Rec = stash_record<E>;
        const uint64_t i = ctx.get_task_id();
        andes_assert(h != nullptr, "stash: buffer not prepared (internal error)\n");
        andes_assert(h->rec_bytes == sizeof(Rec), "stash: element size ", (uint64_t)sizeof(Rec),
                     " != prepared ", (uint64_t)h->rec_bytes, " (internal error)\n");
        andes_assert(i < h->cap, "stash: output index ", i, " >= capacity ", h->cap, "\n");
        Rec* r = stash_records<E>(h);
        r[i].e = E{a...};
        r[i].tag = h->tag;
        // count = max index + 1: one atomic per warp (positions grow along the warp)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const unsigned mask = __activemask();
        const unsigned long long top = (unsigned long long)i + 1ull;
        const unsigned hi = __reduce_max_sync(mask, (unsigned)(top >> 32));
        const unsigned lo = __reduce_max_sync(mask, (unsigned)(top >> 32) == hi ? (unsigned)top : 0u);
        const unsigned long long wmax = ((unsigned long long)hi << 32) | lo;
        if ((unsigned)(__ffs(mask) - 1) == (threadIdx.x & 31u) && *(volatile unsigned long long*)&h->count < wmax)
            atomicMax(&h->count, wmax);
#else
        atomicMax(&h->count, (unsigned long long)i + 1ull);
#endif
        return CudaTuple<stash_handle<E>>{stash_handle<E>{h}};
    }
};
template<> struct is_stash_put<stash_put> : std::true_type {};

/// Next group's fan-out: one task per slot.
struct stash_spawn {
    template<typename Ctx, typename E>
    __device__ auto operator()(Ctx&, stash_handle<E> s) const -> DIMS<1> {
        return DIMS<1>(s.h->count);
    }
};

/// Drops slots that were never written.
struct stash_live {
    template<typename Ctx, typename E>
    __device__ bool operator()(Ctx& ctx, stash_handle<E> s) const {
        return stash_records<E>(s.h)[ctx.get_task_id()].tag == s.h->tag;
    }
};

/// Reloads the element.
struct stash_get {
    template<typename Ctx, typename E>
    __device__ auto operator()(Ctx& ctx, stash_handle<E> s) const -> E {
        return stash_records<E>(s.h)[ctx.get_task_id()].e;
    }
};

/// Called by the one thread that launches a whole-group kernel over n logical
/// tasks: if the holder at index I (the one before the CLOSE) is a stash_put,
/// give it a fresh buffer for n elements of type InPack (the ArgPack entering it).
template<size_t I, typename InPack, typename KArgs>
__device__ inline void stash_prepare(KArgs& kargs, uint64_t n) {
    using HCT = typename KArgs::holder_chain_type_alias;
    if constexpr (I < HCT::num_holders) {
        using H = typename HCT::template holder_at<I>;
        if constexpr (is_stash_put<typename H::lambda_type>::value) {
            using E = typename stash_elem_of<InPack>::type;
            using Rec = stash_record<E>;
            const uint64_t bytes = stash_align16(sizeof(stash_header)) + (n ? n : 1) * sizeof(Rec);
            auto* h = static_cast<stash_header*>(andes::global_malloc(bytes));
            andes_assert(h != nullptr, "chained group: stash allocation failed (", bytes, " bytes)\n");
            unsigned long long z = atomicAdd(&andes_stash_seq, 1ull) + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
            h->tag = z | 1ull;
            h->count = 0; h->cap = n; h->rec_bytes = (unsigned int)sizeof(Rec); h->pad = 0;
            if (register_framework_alloc(h) == ANDES_FRAMEWORK_NO_SLOT) {
                // not tracked: leaks until free_global_allocator (registry full / not initialized)
            }
            __threadfence();
            kargs.holder_chain.holders.template get<I>().lambda.h = h;
        }
    }
}

}  // namespace detail
}  // namespace andes

#endif  // ANDES_GROUP_STASH_CUH
