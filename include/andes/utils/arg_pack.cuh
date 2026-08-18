// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file arg_pack.cuh
 * @brief Argument packing and resolution for GPU tasks
 * 
 * Provides utilities for packing arguments into tuples and resolving
 * future values. Handles automatic unwrapping of futures and type conversions.
 */
 
#ifndef andes_ARG_PACK_CUH
#define andes_ARG_PACK_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <type_traits>
#include <andes/core/future.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/andes_assert.cuh>

namespace andes {

/**
 * @brief Type trait to detect if an operation needs future pointers
 * 
 * Some operations (like FutureToHostOperation) need direct access to
 * future pointers rather than resolved values.
 * 
 * @tparam T Operation type to check
 */
template <typename T>
struct needs_future_ptr : std::false_type {};

// Forward declare FlowTaskFunctor for trait specialization
template <typename InputType, typename... Operations>
struct FlowTaskFunctor;

// Forward declare FutureToHostOperation for trait specialization  
template <typename... HostTypes>
struct FutureToHostOperation;

/// Specialization for FutureToHostOperation
template <typename... HostTypes>
struct needs_future_ptr<FutureToHostOperation<HostTypes...>> : std::true_type {};

template <typename InputType, typename... HostTypes>
struct needs_future_ptr<FlowTaskFunctor<InputType, FutureToHostOperation<HostTypes...>>> : std::true_type {};

/**
 * @brief Resolve argument value (pass-through for non-futures)
 * 
 * @tparam T Argument type
 * @param arg Argument to resolve
 * @return Forwarded argument
 */
template <typename T>
__host__ __device__ decltype(auto) resolve_arg(T&& arg) {
  return std::forward<T>(arg);  // Non-future arguments pass through
}

/**
 * @brief Resolve Future pointer to its value
 * 
 * @tparam T Future value type
 * @param fut Pointer to future
 * @return Resolved value from future
 */
template <typename T>
__host__ __device__ decltype(auto) resolve_arg(const Future<T>* fut) {
  return fut->get();
}

/// Non-const overload
template <typename T>
__host__ __device__ decltype(auto) resolve_arg(Future<T>* fut) {
  return fut->get();
}

// Forward declaration for DeviceFuture (already in andes namespace)
template<typename... ResultTypes>
struct DeviceFuture;

/// Single chokepoint for turning a ready DeviceFuture<Ts...>* into its stored
/// result pack. EVERY site that reads a future argument's value routes through
/// here so a new code path (e.g. a future fast-path kernel) cannot forget the
/// ready-check — the foot-gun behind the typed_reduce_kernel subflow→reduce
/// bug. Returns a reference to the future's result tuple (no copy).
template <typename... ResultTypes>
__device__ decltype(auto) unwrap_future(DeviceFuture<ResultTypes...>* fut) {
  andes_assert(fut != nullptr && fut->is_ready(),
               "DeviceFuture not ready when unwrapped (resolved before its producer set it)\n");
  return (fut->result);
}

/// Overload for DeviceFuture - returns the CudaTuple which will be flattened by apply
template <typename... ResultTypes>
__device__ decltype(auto) resolve_arg(DeviceFuture<ResultTypes...>* fut) {
  return unwrap_future(fut);
}

/**
 * Special resolver that doesn't resolve futures - returns the pointer directly
 */
template <typename T>
__host__ __device__ decltype(auto) resolve_arg_no_future(T&& arg) {
  return std::forward<T>(arg);  // Non-future arguments pass through
}

// Overload for Future pointers - returns pointer directly
template <typename T>
__host__ __device__ decltype(auto) resolve_arg_no_future(const Future<T>* fut) {
  return fut;
}

// Overload for non-const Future pointers - returns pointer directly  
template <typename T>
__host__ __device__ decltype(auto) resolve_arg_no_future(Future<T>* fut) {
  return fut;
}

/**
 * ArgHolder - Storage for individual arguments
 */
template <std::size_t I, typename T>
struct ArgHolder {
  T value;

  __host__ __device__ ArgHolder() : value(T{}) {}
  __host__ __device__ ArgHolder(const T& v) : value(v) {}

  template <typename U>
  __host__ __device__ ArgHolder(U&& v) : value(std::forward<U>(v)) {}

  __host__ __device__ T& get() { return value; }
  __host__ __device__ const T& get() const { return value; }
};

/**
 * ArgPackImpl - Implementation base for ArgPack
 */
template <typename Indices, typename... Args>
struct ArgPackImpl;

template <std::size_t... Is, typename... Args>
struct ArgPackImpl<std::index_sequence<Is...>, Args...>
    : ArgHolder<Is, std::decay_t<Args>>... {
  
  // Default constructor
  __host__ __device__ ArgPackImpl() : ArgHolder<Is, std::decay_t<Args>>(std::decay_t<Args>{})... {}
  
  template <typename... Us>
  __host__ __device__ ArgPackImpl(Us&&... args)
      : ArgHolder<Is, std::decay_t<Args>>(std::forward<Us>(args))... {}

  /**
   * Get argument at index I
   */
  template <std::size_t I>
  __host__ __device__ auto& get() {
    using RawT = typename std::tuple_element<I, std::tuple<Args...>>::type;
    using StoredT = std::decay_t<RawT>;
    return static_cast<ArgHolder<I, StoredT>&>(*this).value;
  }

  template <std::size_t I>
  __host__ __device__ const auto& get() const {
    using RawT = typename std::tuple_element<I, std::tuple<Args...>>::type;
    using StoredT = std::decay_t<RawT>;
    return static_cast<const ArgHolder<I, StoredT>&>(*this).value;
  }

  /**
   * Get raw argument at index I without resolving futures
   */
  template <std::size_t I>
  __host__ __device__ const auto& get_raw() const {
    using RawT = typename std::tuple_element<I, std::tuple<Args...>>::type;
    using StoredT = std::decay_t<RawT>;
    return static_cast<const ArgHolder<I, StoredT>&>(*this).value;
  }

  /**
   * Set argument at index I
   */
  template <std::size_t I, typename U>
  __host__ __device__ void set(U&& value) {
    using RawT = typename std::tuple_element<I, std::tuple<Args...>>::type;
    using StoredT = std::decay_t<RawT>;
    static_cast<ArgHolder<I, StoredT>&>(*this).value = std::forward<U>(value);
  }

  /**
   * Check if all arguments are ready (for futures)
   */
  __device__ bool is_ready() const {
    bool all_ready = (... && is_arg_ready<Is>());

    return all_ready;
  }

  /**
   * Apply function to all arguments
   */
  template <typename F>
  __device__ auto apply(F&& func) const {
    return apply_impl(std::forward<F>(func), std::index_sequence<Is...>{});
  }

  /**
   * Apply function to all arguments by mutable reference (selector pattern)
   */
  template <typename F>
  __device__ auto apply_mut(F&& func) {
    return func(static_cast<ArgHolder<Is, std::decay_t<Args>>&>(*this).value...);
  }

  /**
   * Apply function with context to all arguments
   */
  template <typename F, typename Context>
  __device__ auto apply_with_context(F&& func, Context& ctx) const {
    return apply_with_context_impl(std::forward<F>(func), ctx,
                                   std::index_sequence<Is...>{});
  }

 private:
  template <std::size_t I>
  __device__ bool is_arg_ready() const {
    using RawT = typename std::tuple_element<I, std::tuple<Args...>>::type;
    using StoredT = std::decay_t<RawT>;
    const auto& val = static_cast<const ArgHolder<I, StoredT>&>(*this).value;
    return resolve_ready(val);
  }

  template <typename F, std::size_t... Js>
  __device__ auto apply_impl(F&& func,
                                      std::index_sequence<Js...>) const {
    return func(resolve_arg(get<Js>())...);
  }

  template <typename F, typename Context, std::size_t... Js>
  __device__ auto apply_with_context_impl(
      F&& func, Context& ctx, std::index_sequence<Js...>) const {
    // Resolve all arguments, then flatten any CudaTuples
    return apply_flattened(std::forward<F>(func), ctx, resolve_arg(get<Js>())...);
  }

private:
  // Base case: no CudaTuples to flatten, just call the function
  template <typename F, typename Context, typename... ResolvedArgs>
  __device__ auto apply_flattened(F&& func, Context& ctx, ResolvedArgs&&... args) const {
    return apply_flattened_impl(std::forward<F>(func), ctx, std::forward<ResolvedArgs>(args)...);
  }

  // Base case: no CudaTuples in arguments, call the function
  // Base case: no more args to process
  template <typename F, typename Context>
  __device__ auto apply_flattened_impl(F&& func, Context& ctx) const {
    return func(ctx);
  }

  // Recursive case: first arg is NOT a CudaTuple - keep it and continue
  template <typename F, typename Context, typename FirstArg, typename... RemainingArgs,
            typename = std::enable_if_t<!is_cuda_tuple_v<std::decay_t<FirstArg>>>>
  __device__ auto apply_flattened_impl(F&& func, Context& ctx, FirstArg&& first, RemainingArgs&&... remaining) const {
    // Process remaining args, then prepend this arg to the result
    return apply_flattened_prepend(std::forward<F>(func), ctx, std::forward<FirstArg>(first), std::forward<RemainingArgs>(remaining)...);
  }

  // Recursive case: first arg IS a DeviceFuture pointer - unwrap it
  template <typename F, typename Context, typename... FutureArgs, typename... RemainingArgs>
  __device__ auto apply_flattened_impl(F&& func, Context& ctx, DeviceFuture<FutureArgs...>* future_ptr, RemainingArgs&&... remaining) const {
    auto result = unwrap_future(future_ptr);
    // Unwrap the result tuple and continue
    return apply_flattened_impl(std::forward<F>(func), ctx, result, std::forward<RemainingArgs>(remaining)...);
  }

  // Recursive case: first arg IS a DeviceFuture value (not pointer) - this shouldn't happen but handle it
  template <typename F, typename Context, typename... FutureArgs, typename... RemainingArgs>
  __device__ auto apply_flattened_impl(F&& func, Context& ctx, DeviceFuture<FutureArgs...>& future_ref, RemainingArgs&&... remaining) const {
    auto result = unwrap_future(&future_ref);
    // Unwrap the result tuple and continue
    return apply_flattened_impl(std::forward<F>(func), ctx, result, std::forward<RemainingArgs>(remaining)...);
  }

  // Recursive case: first arg IS a CudaTuple - unpack it (rvalue)
  template <typename F, typename Context, typename... TupleArgs, typename... RemainingArgs>
  __device__ auto apply_flattened_impl(F&& func, Context& ctx,
                                       CudaTuple<TupleArgs...>&& tuple, RemainingArgs&&... remaining) const {
    // Unpack tuple and continue with remaining args
    return apply_flattened_impl_unpack(std::forward<F>(func), ctx, 
                                       std::move(tuple),
                                       std::index_sequence_for<TupleArgs...>{},
                                       std::forward<RemainingArgs>(remaining)...);
  }

  // Recursive case: first arg IS a CudaTuple - unpack it (lvalue)
  template <typename F, typename Context, typename... TupleArgs, typename... RemainingArgs>
  __device__ auto apply_flattened_impl(F&& func, Context& ctx,
                                       CudaTuple<TupleArgs...>& tuple, RemainingArgs&&... remaining) const {
    // Unpack tuple and continue with remaining args
    return apply_flattened_impl_unpack(std::forward<F>(func), ctx, 
                                       std::move(tuple),
                                       std::index_sequence_for<TupleArgs...>{},
                                       std::forward<RemainingArgs>(remaining)...);
  }

  // Helper to unpack CudaTuple and continue
  template <typename F, typename Context, typename... TupleArgs, typename... RemainingArgs, size_t... TupleIs>
  __device__ auto apply_flattened_impl_unpack(F&& func, Context& ctx,
                                               CudaTuple<TupleArgs...>&& tuple,
                                               std::index_sequence<TupleIs...>,
                                               RemainingArgs&&... remaining) const {
    // Unpack tuple elements and continue
    return apply_flattened_impl(std::forward<F>(func), ctx,
                                tuple.template get<TupleIs>()...,
                                std::forward<RemainingArgs>(remaining)...);
  }

  // Helper to prepend a processed arg
  template <typename F, typename Context, typename FirstArg, typename... RemainingArgs>
  __device__ auto apply_flattened_prepend(F&& func, Context& ctx, FirstArg&& first, RemainingArgs&&... remaining) const {
    // Create a lambda that captures the first arg and calls the original function with it prepended
    auto prepended_func = [&func, &first](Context& ctx, auto&&... rest_args) -> decltype(auto) {
      return func(ctx, std::forward<FirstArg>(first), std::forward<decltype(rest_args)>(rest_args)...);
    };
    // Process remaining args with the prepended function
    return apply_flattened_impl(prepended_func, ctx, std::forward<RemainingArgs>(remaining)...);
  }

public:

  /**
   * Helper to check if an argument is ready - overloaded for different types
   */
  template <typename T>
  __device__ bool resolve_ready(const T& val) const {
    return true;  // Non-future arguments are always ready
  }

  // Overload for Future pointers
  template <typename T>
  __device__ bool resolve_ready(const Future<T>* fut) const {
    if (fut == nullptr) {
      if (threadIdx.x == 0) {
        printf("    Future pointer is NULL!\n");
      }
      return false;
    }

    bool ready = fut->is_ready();
    if (!ready && threadIdx.x == 0) {
      printf("    Future %p is not ready - investigating...\n", fut);

      // Try to safely access future state
      __threadfence();  // Ensure memory consistency

      // Check if we can access the base class safely
      const FutureBase* base = static_cast<const FutureBase*>(fut);
      if (base != nullptr) {
        printf("    Future base: counter=%u, value_set=%s\n", base->counter,
               base->value_set ? "true" : "false");
      }
    }
    return ready;
  }

  // Overload for non-const Future pointers
  template <typename T>
  __device__ bool resolve_ready(Future<T>* fut) const {

    andes_assert(fut != nullptr, "Bad future ptr in resolve\n");

    bool ready = fut->is_ready();
    return ready;
  }
};

/**
 * ArgPack - Container for function arguments with future support
 */
template <typename... Args>
struct ArgPack : ArgPackImpl<std::index_sequence_for<Args...>, Args...> {
  using Base = ArgPackImpl<std::index_sequence_for<Args...>, Args...>;
  using as_tuple_type = CudaTuple<Args...>;  // Type alias for extracting arg types

  // Default constructor - creates default-constructed arguments
  __host__ __device__ ArgPack() : Base(std::decay_t<Args>{}...) {}

  // Constrained variadic constructor - disabled for ArgPack types
  template <typename... Us, 
            typename = std::enable_if_t<sizeof...(Us) == sizeof...(Args) && 
                                       !(sizeof...(Us) == 1 && std::is_same_v<std::decay_t<std::tuple_element_t<0, std::tuple<Us...>>>, ArgPack>)>>
  __host__ __device__ ArgPack(Us&&... args) : Base(std::forward<Us>(args)...) {}

  /**
   * @brief Unwrap all arguments (including DeviceFutures) and return as CudaTuple
   */
  __device__ auto unwrap_all() const {
    return unwrap_args_impl(std::index_sequence_for<Args...>{});
  }

private:
  // Helper to unwrap individual arguments recursively
  template<typename T>
  __device__ auto unwrap_single(const T& arg) const {
    return arg;  // Non-future args pass through
  }

  template<typename... FutureArgs>
  __device__ auto unwrap_single(DeviceFuture<FutureArgs...>* future_ptr) const {
    // Recursively unwrap the result in case it contains more futures
    return unwrap_tuple_elements(unwrap_future(future_ptr), std::index_sequence_for<FutureArgs...>{});
  }

  // Helper to unwrap elements of a tuple
  template<typename... Ts, size_t... Is>
  __device__ auto unwrap_tuple_elements(const CudaTuple<Ts...>& tuple, std::index_sequence<Is...>) const {
    return wrap(unwrap_single(tuple.template get<Is>())...);
  }

  // Unwrap all args and return as tuple
  template<size_t... Is>
  __device__ auto unwrap_args_impl(std::index_sequence<Is...>) const {
    return wrap(unwrap_single(this->template get<Is>())...);
  }

public:
  
  // Explicit copy and move constructors
  ArgPack(const ArgPack& other) = default;
  ArgPack(ArgPack&& other) = default;
  ArgPack& operator=(const ArgPack& other) = default;
  ArgPack& operator=(ArgPack&& other) = default;

  using Base::apply;
  using Base::apply_with_context;
  using Base::get;
  using Base::is_ready;

  /**
   * Get the number of arguments
   */
  __host__ __device__ constexpr size_t size() const { return sizeof...(Args); }
};

/**
 * ArgPack specialization for empty argument list
 */
template <>
struct ArgPack<> {
  using as_tuple_type = CudaTuple<>;  // Empty tuple type
  
  ArgPack() = default;
  
  __host__ __device__ constexpr size_t size() const { return 0; }
  
  template <typename F>
  __device__ auto apply(F&& func) const {
    return func();
  }
  
  template <typename F, typename Context>
  __device__ auto apply_with_context(F&& func, Context& ctx) const {
    return func(ctx);
  }
};

/**
 * Factory function to create an ArgPack
 */
template <typename... Args>
__host__ __device__ auto make_arg_pack(Args&&... args) {
    if constexpr (sizeof...(Args) == 1) {
        // Single argument case - check if it's a CudaTuple
        auto single_arg = (std::forward<Args>(args), ...);
        if constexpr (is_cuda_tuple_v<std::decay_t<decltype(single_arg)>>) {
            return tuple_to_argpack(single_arg);
        } else {
            // Decay types to avoid references in ArgPack
            return ArgPack<std::decay_t<Args>...>(std::forward<Args>(args)...);
        }
    } else {
        // Multiple arguments, decay types to avoid references
        return ArgPack<std::decay_t<Args>...>(std::forward<Args>(args)...);
    }
}

/**
 * Helper to convert CudaTuple to ArgPack
 */
template <typename... Args>
__host__ __device__ ArgPack<Args...> tuple_to_argpack(const CudaTuple<Args...>& tuple) {
    return tuple_to_argpack_impl(tuple, std::index_sequence_for<Args...>{});
}

template <typename... Args, size_t... Is>
__host__ __device__ ArgPack<Args...> tuple_to_argpack_impl(const CudaTuple<Args...>& tuple, std::index_sequence<Is...>) {
    return ArgPack<Args...>(tuple.template get<Is>()...);
}

/**
 * Helper to convert ArgPack to CudaTuple
 */
template <typename... Args>
__host__ __device__ CudaTuple<Args...> argpack_to_tuple(const ArgPack<Args...>& pack) {
    return argpack_to_tuple_impl(pack, std::index_sequence_for<Args...>{});
}

template <typename... Args, size_t... Is>
__host__ __device__ CudaTuple<Args...> argpack_to_tuple_impl(const ArgPack<Args...>& pack, std::index_sequence<Is...>) {
    return CudaTuple<Args...>(pack.template get<Is>()...);
}

/**
 * Helper to concatenate ArgPack with CudaTuple
 */
template <typename... Args1, typename... Args2, size_t... Is, size_t... Js>
__host__ __device__ ArgPack<Args1..., Args2...> concat_argpack_tuple_impl(
    const ArgPack<Args1...>& pack, const CudaTuple<Args2...>& tuple,
    std::index_sequence<Is...>, std::index_sequence<Js...>) {
    return ArgPack<Args1..., Args2...>(pack.template get<Is>()..., tuple.template get<Js>()...);
}

template <typename... Args1, typename... Args2>
__host__ __device__ ArgPack<Args1..., Args2...> concat_argpack_tuple(
    const ArgPack<Args1...>& pack, const CudaTuple<Args2...>& tuple) {
    return concat_argpack_tuple_impl(pack, tuple,
                                     std::index_sequence_for<Args1...>{},
                                     std::index_sequence_for<Args2...>{});
}

// ensure_argpack: convert CudaTuple to ArgPack, pass ArgPack through
template<typename... Args>
__host__ __device__ ArgPack<Args...> ensure_argpack(const ArgPack<Args...>& pack) { return pack; }

template<typename... Args>
__host__ __device__ ArgPack<Args...> ensure_argpack(const CudaTuple<Args...>& tuple) {
    return tuple_to_argpack(tuple);
}

/**
 * Helper to create a default-constructed ArgPack for type deduction
 * This is never actually executed - only used for compile-time type inference
 */
template<typename... Args>
__host__ __device__ ArgPack<Args...> make_default_argpack() {
  return ArgPack<Args...>();
}

}  // namespace andes

/**
 * Type trait to check if a type is an ArgPack
 */
template <typename T>
struct is_arg_pack : std::false_type {};

template <typename... Args>
struct is_arg_pack<andes::ArgPack<Args...>> : std::true_type {};

template <typename T>
constexpr bool is_arg_pack_v = is_arg_pack<std::decay_t<T>>::value;

#endif  // andes_ARG_PACK_CUH