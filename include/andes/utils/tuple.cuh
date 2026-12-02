// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file tuple.cuh
 * @brief GPU-compatible tuple implementation for andes
 * 
 * Provides a CUDA-compatible tuple type that works on both host and device.
 * Supports compile-time indexing, unwrapping, and efficient storage.
 */

#ifndef andes_TUPLE_CUH
#define andes_TUPLE_CUH

#include <cuda.h>
#include <andes/utils/pack_element.cuh>
#include <cuda_runtime_api.h>

#include <type_traits>
#include <utility>

namespace andes {

/**
 * @brief Storage for individual tuple elements
 * 
 * Uses Empty Base Optimization (EBO) for zero-size types.
 * 
 * @tparam I Index of this element in the tuple
 * @tparam T Type of the stored value
 */
template <size_t I, typename T>
struct TupleLeaf {
  static_assert(!std::is_void_v<T>, "TupleLeaf cannot store void");

  T value;  ///< Stored value

  TupleLeaf() = default;
  
  /**
   * @brief Construct from lvalue
   * @param v Value to copy
   */
  __host__ __device__ TupleLeaf(const T& v) : value(v) {}
  
  /**
   * @brief Construct from rvalue
   * @param v Value to move
   */
  __host__ __device__ TupleLeaf(T&& v) : value(std::move(v)) {}
  
  TupleLeaf(const TupleLeaf& other) = default;
  TupleLeaf(TupleLeaf&& other) = default;
  TupleLeaf& operator=(const TupleLeaf& other) = default;
  TupleLeaf& operator=(TupleLeaf&& other) = default;

  /**
   * @brief Get reference to stored value
   * @return Reference to value
   */
  __host__ __device__ T& get() { return value; }
  
  /**
   * @brief Get const reference to stored value
   * @return Const reference to value
   */
  __host__ __device__ const T& get() const { return value; }
  
  /**
   * @brief Set the stored value
   * @param val New value
   */
  __host__ __device__ void set(const T& val) { value = val; }
};

// Forward declaration for CudaTuple
template <typename... Ts>
struct CudaTuple;

/**
 * @brief Implementation base for CudaTuple using multiple inheritance
 * 
 * Inherits from TupleLeaf for each element, enabling efficient storage
 * and compile-time indexing.
 * 
 * @tparam Indices Index sequence for tuple elements
 * @tparam Ts Types of tuple elements
 */
template <typename Indices, typename... Ts>
struct TupleImpl;

template <size_t... Is, typename... Ts>
struct TupleImpl<std::index_sequence<Is...>, Ts...> : TupleLeaf<Is, Ts>... {
  /**
   * @brief Construct tuple from values
   * @param args Values to store (handles empty case too)
   */
  __host__ __device__ TupleImpl(Ts... args) : TupleLeaf<Is, Ts>{args}... {}

  /**
   * @brief Get element at index I
   * @tparam I Index of element
   * @return Reference to element
   */
  template <size_t I>
  __host__ __device__ auto& get() {
    return TupleLeaf<
        I, andes::pack_element_t<I, Ts...>>::get();
  }

  /**
   * @brief Get const element at index I
   * @tparam I Index of element
   * @return Const reference to element
   */
  template <size_t I>
  __host__ __device__ const auto& get() const {
    return TupleLeaf<
        I, andes::pack_element_t<I, Ts...>>::get();
  }

  /**
   * @brief Set element at index I
   * @tparam I Index of element
   * @tparam T Type of value
   * @param val New value
   */
  template <size_t I, typename T>
  __host__ __device__ void set(const T& val) {
    TupleLeaf<I, andes::pack_element_t<I, Ts...>>::set(
        val);
  }
};


/**
 * @brief Helper for partial tuple assignment - forward declaration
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

  // Default ctor for non-empty CudaTuple — value-initialises each
  // element. Gated by `requires` so it does NOT collide with the
  // variadic CudaTuple() instantiation for an empty Ts pack (which is
  // the canonical "no-args" ctor). Required so multi-field reducers
  // can keep a CudaTuple as their accumulator type: the ReducerWrapper
  // relies on default-construction of its value_type (member-init
  // breaks NVCC 12.8 — see reducer_wrapper.cuh).
  __host__ __device__ CudaTuple()
      requires (sizeof...(Ts) > 0 && (std::is_default_constructible_v<Ts> && ...))
      : Base(Ts{}...) {}

  // Explicit copy and move constructors
  CudaTuple(const CudaTuple& other) = default;
  CudaTuple(CudaTuple&& other) = default;
  CudaTuple& operator=(const CudaTuple& other) = default;
  CudaTuple& operator=(CudaTuple&& other) = default;

  // Implicit conversion constructor for compatible types
  template<typename... OtherTypes,
           typename = typename std::enable_if<
               sizeof...(Ts) == sizeof...(OtherTypes) &&
               andes::all_convertible<andes::type_list<OtherTypes...>, andes::type_list<Ts...>>::value
           >::type>
  __host__ __device__ CudaTuple(const CudaTuple<OtherTypes...>& other) 
    : Base(convert_helper(other, std::index_sequence_for<Ts...>{})) {
  }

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
  template <typename... OtherTypes, size_t... Is>
  __host__ __device__ static CudaTuple convert_helper(const CudaTuple<OtherTypes...>& other, 
                                                       std::index_sequence<Is...>) {
    return CudaTuple(static_cast<Ts>(other.template get<Is>())...);
  }

  template <size_t Index, typename... OtherTypes>
  __host__ __device__ void convert_from(const CudaTuple<OtherTypes...>& other) {
    if constexpr (Index < sizeof...(Ts)) {
      this->template get<Index>() = static_cast<andes::pack_element_t<Index, Ts...>>(
          other.template get<Index>()
      );
      convert_from<Index + 1>(other);
    }
  }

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

/**
 * Wrap - Create a CudaTuple from variadic arguments
 */
template <typename... Ts>
__host__ __device__ CudaTuple<Ts...> wrap(Ts... args) {
  return CudaTuple<Ts...>(args...);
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

/**
 * Helper to create a default-constructed CudaTuple for type deduction
 * This is never actually executed - only used for compile-time type inference
 */
template<typename... Ts>
__host__ __device__ CudaTuple<Ts...> make_default_tuple() {
  return CudaTuple<Ts...>(Ts{}...);
}

}  // namespace andes

// Structured bindings: auto [id, count] = t;  (member get<I>() is found by the binding rules)
namespace std {
template<typename... Ts>
struct tuple_size<::andes::CudaTuple<Ts...>> : std::integral_constant<size_t, sizeof...(Ts)> {};
template<size_t I, typename... Ts>
struct tuple_element<I, ::andes::CudaTuple<Ts...>> { using type = ::andes::pack_element_t<I, Ts...>; };
}  // namespace std

#endif  // andes_TUPLE_CUH