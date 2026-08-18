// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_ALLOCATION
#define ANDES_ALLOCATION

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <type_traits>

namespace andes {

/**
 * TupleLeaf - Storage for individual tuple elements
 */
template <size_t I, typename T>
struct TupleLeaf {
  static_assert(!std::is_void_v<T>, "TupleLeaf cannot store void");

  T value;

  TupleLeaf() = default;
  __host__ __device__ TupleLeaf(const T& v) : value(v) {}
  __host__ __device__ TupleLeaf(T&& v) : value(std::move(v)) {}
  
  // Explicit copy constructors
  TupleLeaf(const TupleLeaf& other) = default;
  TupleLeaf(TupleLeaf&& other) = default;
  TupleLeaf& operator=(const TupleLeaf& other) = default;
  TupleLeaf& operator=(TupleLeaf&& other) = default;

  __host__ __device__ T& get() { return value; }
  __host__ __device__ const T& get() const { return value; }
  __host__ __device__ void set(const T& val) { value = val; }
};

/**
 * Forward declaration for CudaTuple
 */
template <typename... Ts>
struct CudaTuple;

/**
 * TupleImpl - Implementation base for CudaTuple
 */
template <typename Indices, typename... Ts>
struct TupleImpl;

template <size_t... Is, typename... Ts>
struct TupleImpl<std::index_sequence<Is...>, Ts...> : TupleLeaf<Is, Ts>... {
  // Constructor to forward-initialize all values (handles empty case too)
  __host__ __device__ TupleImpl(Ts... args) : TupleLeaf<Is, Ts>{args}... {}

  template <size_t I>
  __host__ __device__ auto& get() {
    return TupleLeaf<
        I, typename std::tuple_element<I, std::tuple<Ts...>>::type>::get();
  }

  template <size_t I>
  __host__ __device__ const auto& get() const {
    return TupleLeaf<
        I, typename std::tuple_element<I, std::tuple<Ts...>>::type>::get();
  }

  template <size_t I, typename T>
  __host__ __device__ void set(const T& val) {
    TupleLeaf<I, typename std::tuple_element<I, std::tuple<Ts...>>::type>::set(
        val);
  }
};


/**
 * Helper for partial tuple assignment - forward declaration
 */
template <size_t Offset, typename DstTuple, typename SrcTuple, size_t... Is>
__host__ __device__ void partial_tuple_assign_impl(DstTuple& dst,
                                                   const SrcTuple& src,
                                                   std::index_sequence<Is...>);

/**
 * Partial assignment between tuples - forward declaration
 */
template <size_t Offset, typename... DstTs, typename... SrcTs>
__host__ __device__ void partial_tuple_assign(CudaTuple<DstTs...>& dst,
                                              const CudaTuple<SrcTs...>& src);

/**
 * CudaTuple - Main tuple implementation for CUDA
 */
template <typename... Ts>
struct CudaTuple : TupleImpl<std::index_sequence_for<Ts...>, Ts...> {
  static_assert((!std::is_void_v<Ts> && ...),
                "CudaTuple cannot hold void types");

  using Base = TupleImpl<std::index_sequence_for<Ts...>, Ts...>;

  __host__ __device__ CudaTuple(Ts... args) : Base(args...) {}
  
  // Explicit copy and move constructors
  CudaTuple(const CudaTuple& other) = default;
  CudaTuple(CudaTuple&& other) = default;
  CudaTuple& operator=(const CudaTuple& other) = default;
  CudaTuple& operator=(CudaTuple&& other) = default;

  using Base::get;
  using Base::set;

  /**
   * Partial assignment from another tuple
   */
  template <size_t Offset, typename... Us>
  __host__ __device__ void set(const CudaTuple<Us...>& other) {
    partial_tuple_assign<Offset>(*this, other);
  }

  /**
   * Get the size of the tuple
   */
  __host__ __device__ static constexpr size_t size() { return sizeof...(Ts); }

  /**
   * Create an empty tuple of this type
   */
  __host__ __device__ static CudaTuple make_empty() {
    return CudaTuple(Ts{}...);
  }

  /**
   * Apply a function to all elements of the tuple
   */
  template <typename F>
  __host__ __device__ auto apply(F&& func) const {
    return apply_impl(std::forward<F>(func), std::index_sequence_for<Ts...>{});
  }

  /**
   * Apply a function with context to all elements
   */
  template <typename F, typename Context>
  __host__ __device__ auto apply_with_context(F&& func, Context& ctx) const {
    return apply_with_context_impl(std::forward<F>(func), ctx,
                                   std::index_sequence_for<Ts...>{});
  }

  /**
   * Equality comparison
   */
  __host__ __device__ bool operator==(const CudaTuple& other) const {
    return equals_impl(other, std::index_sequence_for<Ts...>{});
  }

 private:
  template <typename F, size_t... Is>
  __host__ __device__ auto apply_impl(F&& func,
                                      std::index_sequence<Is...>) const {
    return func(this->template get<Is>()...);
  }

  template <typename F, typename Context, size_t... Is>
  __host__ __device__ auto apply_with_context_impl(
      F&& func, Context& ctx, std::index_sequence<Is...>) const {
    return func(ctx, this->template get<Is>()...);
  }

  template <size_t... Is>
  __host__ __device__ bool equals_impl(const CudaTuple& other,
                                       std::index_sequence<Is...>) const {
    return ((this->template get<Is>() == other.template get<Is>()) && ...);
  }
};

/**
 * Helper for partial tuple assignment - implementation
 */
template <size_t Offset, typename DstTuple, typename SrcTuple, size_t... Is>
__host__ __device__ void partial_tuple_assign_impl(DstTuple& dst,
                                                   const SrcTuple& src,
                                                   std::index_sequence<Is...>) {
  (dst.template set<Offset + Is>(src.template get<Is>()), ...);
}

/**
 * Partial assignment between tuples - implementation
 */
template <size_t Offset, typename... DstTs, typename... SrcTs>
__host__ __device__ void partial_tuple_assign(CudaTuple<DstTs...>& dst,
                                              const CudaTuple<SrcTs...>& src) {
  static_assert(sizeof...(SrcTs) + Offset <= sizeof...(DstTs),
                "Out-of-bounds partial assignment");
  partial_tuple_assign_impl<Offset>(dst, src,
                                    std::index_sequence_for<SrcTs...>{});
}

/**
 * Helper functions for tuple creation
 */
template <typename... Ts>
__host__ __device__ CudaTuple<std::decay_t<Ts>...> make_tuple(Ts&&... args) {
  return CudaTuple<std::decay_t<Ts>...>(std::forward<Ts>(args)...);
}

template <typename... Ts>
__host__ __device__ CudaTuple<Ts...> make_empty() {
  return CudaTuple<Ts...>(Ts{}...);
}


/**
 * Tuple concatenation
 */
template <typename... Ts, typename... Us>
__host__ __device__ CudaTuple<Ts..., Us...> tuple_cat(
    const CudaTuple<Ts...>& t1, const CudaTuple<Us...>& t2) {
  return tuple_cat_impl(t1, t2, std::index_sequence_for<Ts...>{},
                        std::index_sequence_for<Us...>{});
}

template <typename... Ts, typename... Us, size_t... Is, size_t... Js>
__host__ __device__ CudaTuple<Ts..., Us...> tuple_cat_impl(
    const CudaTuple<Ts...>& t1, const CudaTuple<Us...>& t2,
    std::index_sequence<Is...>, std::index_sequence<Js...>) {
  return CudaTuple<Ts..., Us...>(t1.template get<Is>()...,
                                 t2.template get<Js>()...);
}

}  // namespace andes

#endif  // andes_TUPLE_CUH