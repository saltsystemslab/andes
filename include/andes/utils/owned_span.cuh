// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file owned_span.cuh
 * @brief andes::owned_span<T> — a variable-length, reference-counted array
 * argument for frontier entries (e.g. a cube of k literals).
 *
 * Storage comes from the device allocator (Gallatin) with a small header that
 * holds the length and a reference count. The frontier owns one reference per
 * entry: after an entry has been processed (or is skipped by cancellation, or
 * dropped because the frontier could not grow) the frontier releases the
 * spans among its arguments, and the storage is freed when the last reference
 * goes. To keep a span alive beyond its entry — most often to hand it to a
 * child — call retain() once per extra owner before spawning:
 *
 *   struct Expand {
 *     template <class Ctx>
 *     __device__ CudaTuple<> operator()(Ctx& ctx, andes::owned_span<int> cube) {
 *       auto child = andes::owned_span<int>::make(cube.size() + 1);  // new cube
 *       for (uint32_t i = 0; i < cube.size(); ++i) child[i] = cube[i];
 *       child[cube.size()] = next_literal(cube);
 *       ctx.spawn(child);              // the child entry owns `child`
 *       // `cube` is released by the frontier after this entry returns
 *       return wrap();
 *     }
 *   };
 *
 * A span is 16 bytes (pointer + length), trivially copyable, and safe to pass
 * through ArgPacks. make() returns an empty span (data() == nullptr) when the
 * allocator is exhausted; check `if (!s)`. Outside a frontier (e.g. a span in a
 * device global) the owner calls release() itself.
 */
#ifndef ANDES_OWNED_SPAN_CUH
#define ANDES_OWNED_SPAN_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <andes/utils/global_allocator.cuh>

namespace andes {

namespace owned_span_detail {
struct alignas(16) header {
    unsigned int refs;
    unsigned int size;
    unsigned long long pad;
};
}  // namespace owned_span_detail

template <typename T>
class owned_span {
    static_assert(std::is_trivially_copyable_v<T>, "owned_span<T> needs a trivially copyable T");
    static_assert(alignof(T) <= 16, "owned_span<T>: T alignment above 16 is not supported");
    T* data_ = nullptr;
    uint32_t size_ = 0;

    __device__ owned_span_detail::header* hdr() const {
        return reinterpret_cast<owned_span_detail::header*>(reinterpret_cast<char*>(data_) - sizeof(owned_span_detail::header));
    }

public:
    using value_type = T;
    owned_span() = default;

    /// Allocate n elements (uninitialized) with one reference. Empty span if
    /// the allocator is exhausted.
    __device__ static owned_span make(uint32_t n) {
        owned_span s;
        void* mem = andes::global_malloc(sizeof(owned_span_detail::header) + (size_t)n * sizeof(T));
        if (mem == nullptr) return s;
        auto* h = static_cast<owned_span_detail::header*>(mem);
        h->refs = 1u;
        h->size = n;
        s.data_ = reinterpret_cast<T*>(h + 1);
        s.size_ = n;
        return s;
    }
    /// make(n) and copy n elements from src.
    __device__ static owned_span copy_of(const T* src, uint32_t n) {
        owned_span s = make(n);
        if (s.data_) for (uint32_t i = 0; i < n; ++i) s.data_[i] = src[i];
        return s;
    }

    __host__ __device__ T* data() const { return data_; }
    __host__ __device__ uint32_t size() const { return size_; }
    __host__ __device__ bool empty() const { return size_ == 0; }
    __host__ __device__ explicit operator bool() const { return data_ != nullptr; }
    __device__ T& operator[](uint32_t i) const { return data_[i]; }
    __device__ T* begin() const { return data_; }
    __device__ T* end() const { return data_ + size_; }

    /// Add an owner (e.g. before passing the span to a child entry).
    __device__ void retain() const {
        if (data_) atomicAdd(&hdr()->refs, 1u);
    }
    /// Drop an owner; frees the storage with the last one.
    __device__ void release() const {
        if (data_ == nullptr) return;
        __threadfence();
        if (atomicSub(&hdr()->refs, 1u) == 1u) andes::global_free(hdr());
    }
    /// Current reference count (diagnostics).
    __device__ unsigned int use_count() const { return data_ ? *reinterpret_cast<volatile unsigned int*>(&hdr()->refs) : 0u; }
};

template <typename X> struct is_owned_span : std::false_type {};
template <typename T> struct is_owned_span<owned_span<T>> : std::true_type {};

namespace owned_span_detail {
template <typename... Args>
struct pack_has_span : std::bool_constant<(is_owned_span<std::decay_t<Args>>::value || ...)> {};
}  // namespace owned_span_detail

}  // namespace andes

#endif  // ANDES_OWNED_SPAN_CUH
