// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file future.cuh
 * @brief Future types for asynchronous task coordination and result handling
 * 
 * Provides futures for managing asynchronous GPU task execution with automatic
 * reference counting, readiness tracking, and unified handling of both simple
 * types and CudaTuples.
 */

#ifndef andes_FUTURE_CUH
#define andes_FUTURE_CUH

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <gallatin/allocators/alloc_utils.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

/**
 * @brief Type trait to detect CudaTuple types for automatic unwrapping
 * 
 * @tparam T Type to check
 */
template <typename T>
struct is_cuda_tuple : std::false_type {};

template <typename... Args>
struct is_cuda_tuple<CudaTuple<Args...>> : std::true_type {};

template <typename T>
constexpr bool is_cuda_tuple_v = is_cuda_tuple<T>::value;

/**
 * @brief Base class for all futures providing reference counting and readiness tracking
 * 
 * Manages the lifecycle of asynchronous results with atomic reference counting
 * and completion tracking. Supports both host and device access.
 */
struct FutureBase {
  uint32_t counter;                ///< Reference counter for lifetime management
  bool value_set;                  ///< Whether the result value has been set
  uint32_t expected_completions;   ///< How many tasks should complete
  uint32_t actual_completions;     ///< How many tasks have completed
  bool flow_managed;               ///< True if created by flow system and should be auto-freed

  /**
   * @brief Construct a new FutureBase
   */
  __host__ __device__ FutureBase()
      : counter(0),
        value_set(false),
        expected_completions(1),
        actual_completions(0),
        flow_managed(false) {}

  /**
   * @brief Check if the future is ready (all references released and tasks completed)
   * 
   * @return true if ready, false otherwise
   * 
   * @note Uses GPU memory semantics on device, simple reads on host
   */
  __host__ __device__ virtual bool is_ready() const {
#ifdef __CUDA_ARCH__
    // Device code - use GPU memory semantics
    uint32_t res;
    asm volatile("ld.gpu.acquire.u32 %0, [%1];" : "=r"(res) : "l"(&counter));
    __threadfence();

    uint32_t completions;
    asm volatile("ld.gpu.acquire.u32 %0, [%1];"
                 : "=r"(completions)
                 : "l"(&actual_completions));
    __threadfence();

    // Ready when all references released AND all expected tasks completed
    return res == 0 && completions >= expected_completions;
#else
    // Host code - simple read
    return counter == 0 && actual_completions >= expected_completions;
#endif
  }

  /**
   * @brief Acquire a reference to this future (increment counter)
   */
  __host__ __device__ void acquire() {
#ifdef __CUDA_ARCH__
    atomicAdd(&counter, 1);
#else
    // Host code - would need proper synchronization in real implementation
    counter++;
#endif
  }

  /**
   * @brief Release a reference to this future (decrement counter)
   */
  __host__ __device__ void release() {
#ifdef __CUDA_ARCH__
    atomicSub(&counter, 1U);
#else
    // Host code - would need proper synchronization in real implementation
    counter--;
#endif
  }

  /**
   * @brief Mark that the value has been set
   */
  __host__ __device__ void mark_set() { value_set = true; }

  /**
   * @brief Mark that a task has completed
   */
  __host__ __device__ void mark_completed() {
#ifdef __CUDA_ARCH__
    atomicAdd(&actual_completions, 1U);
#else
    actual_completions++;
#endif
#ifdef ANDES_DEBUG
    printf("Future %p: Completion %u/%u\n", this, actual_completions,
           expected_completions);
#endif
  }

  /**
   * @brief Set the expected number of task completions
   * 
   * @param count Number of tasks that should complete before future is ready
   */
  __host__ __device__ void set_expected_completions(uint32_t count) {
    expected_completions = count;
#ifdef ANDES_DEBUG
    printf("Future %p: Expecting %u completions\n", this, count);
#endif
  }

  FutureBase(const FutureBase& other) = default;
  FutureBase& operator=(const FutureBase& other) = default;
};

/**
 * Future - Represents a value that will be available in the future
 *
 * Futures are used to pass dependencies between tasks in the flow.
 * They support multiple result types through variadic templates.
 */
template <typename... Ts>
class Future : public FutureBase {
 private:
  CudaTuple<Ts...> result_;

 public:
  using result_type = CudaTuple<Ts...>;

  __host__ __device__ Future() : FutureBase() {}

  Future(const Future& other) = default;
  Future& operator=(const Future& other) = default;

  /**
   * Get the value at index I
   */
  template <size_t I>
  __host__ __device__ auto& get() const {
    return result_.template get<I>();
  }

  template <size_t I>
  __host__ __device__ auto& get() {
    return result_.template get<I>();
  }

  /**
   * Set method that handles both simple types and CudaTuples
   * For CudaTuples, unpacks elements starting from Index
   */
  template <size_t Index = 0, typename T>
  __host__ __device__ void set(const T& val) {
    if constexpr (is_cuda_tuple_v<T>) {
      // Unpack CudaTuple elements starting from Index
      set_tuple_elements<Index>(val, std::make_index_sequence<T::size()>{});
    } else {
      // Simple type - set at Index
      result_.template set<Index>(val);
      mark_set();
    }
  }

 private:
  template <size_t StartIndex, typename TupleType, size_t... Is>
  __host__ __device__ void set_tuple_elements(const TupleType& tuple,
                                              std::index_sequence<Is...>) {
    (result_.template set<StartIndex + Is>(tuple.template get<Is>()), ...);
    mark_set();  // Mark as set after all elements are written
  }

 public:
  /**
   * Factory method to create a new future
   */
  __host__ __device__ static Future<Ts...>* make_future() {
    using future_type = Future<Ts...>;

#ifdef __CUDA_ARCH__
    // Device code - use GPU allocator
    void* memory = andes::global_malloc(sizeof(future_type));
    ANDES_CHECK(memory != nullptr,
        "allocator OOM allocating a %llu-byte future — the device pool is "
        "exhausted. Raise pool_bytes in init_global_allocator / scoped_runtime.",
        (unsigned long long)sizeof(future_type));
    future_type* future = new (memory) future_type();
    return future;
#else
    // Host code - use pinned memory for host-device access
    void* memory;
    cudaMallocHost(&memory, sizeof(future_type));
    future_type* future = new (memory) future_type();
    return future;
#endif
  }

  /**
   * Get the underlying result tuple
   */
  __host__ __device__ const result_type& get_result() const { return result_; }
  __host__ __device__ result_type& get_result() { return result_; }
};

/**
 * Specialization for single-value futures
 */
template <typename T>
class Future<T> : public FutureBase {
 private:
  T result_;

 public:
  using result_type = T;

  __host__ __device__ Future() : FutureBase() {}

  Future(const Future& other) = default;
  Future& operator=(const Future& other) = default;

  /**
   * Get the value
   */
  __host__ __device__ const T& get() const { return result_; }
  __host__ __device__ T& get() { return result_; }

  /**
   * Set the value
   */
  __host__ __device__ void set(const T& val) {
    result_ = val;
    mark_set();
  }

  /**
   * Check if future has been written to (not just completed)
   */
  __host__ __device__ bool is_written() const {
    return value_set;
  }

  /**
   * Set the value with index (for compatibility with multi-value futures)
   */
  template <size_t I>
  __host__ __device__ void set(const T& val) {
    static_assert(I == 0, "Single-value future only supports index 0");
    result_ = val;
    mark_set();
  }

  /**
   * Factory method to create a new future
   */
  __host__ __device__ static Future<T>* make_future() {
    using future_type = Future<T>;

#ifdef __CUDA_ARCH__
    // Device code - use GPU allocator
    void* memory = andes::global_malloc(sizeof(future_type));
    ANDES_CHECK(memory != nullptr,
        "allocator OOM allocating a %llu-byte future — the device pool is "
        "exhausted. Raise pool_bytes in init_global_allocator / scoped_runtime.",
        (unsigned long long)sizeof(future_type));
    future_type* future = new (memory) future_type();
    return future;
#else
    // Host code - use pinned memory for host-device access
    void* memory;
    cudaMallocHost(&memory, sizeof(future_type));
    future_type* future = new (memory) future_type();
    return future;
#endif
  }


  /**
   * Get the underlying result
   */
  __host__ __device__ const result_type& get_result() const { return result_; }
  __host__ __device__ result_type& get_result() { return result_; }
};

/**
 * Specialization for void futures (no result)
 */
template <>
class Future<void> : public FutureBase {
 public:
  using result_type = void;

  __host__ __device__ Future() : FutureBase() {}

  Future(const Future& other) = default;
  Future& operator=(const Future& other) = default;

  /**
   * Mark as complete (no value to set)
   */
  __host__ __device__ void set() {
    // Nothing to set for void futures
  }

  /**
   * Mark as complete with index (for compatibility with multi-value futures)
   */
  template <size_t I>
  __host__ __device__ void set() {
    // Nothing to set for void futures
  }

  /**
   * Factory method to create a new future
   */
  __host__ __device__ static Future<void>* make_future() {
    using future_type = Future<void>;

#ifdef __CUDA_ARCH__
    // Device code - use GPU allocator
    void* memory = andes::global_malloc(sizeof(future_type));
    ANDES_CHECK(memory != nullptr,
        "allocator OOM allocating a %llu-byte future — the device pool is "
        "exhausted. Raise pool_bytes in init_global_allocator / scoped_runtime.",
        (unsigned long long)sizeof(future_type));
    future_type* future = new (memory) future_type();
    return future;
#else
    // Host code - use pinned memory for host-device access
    void* memory;
    cudaMallocHost(&memory, sizeof(future_type));
    future_type* future = new (memory) future_type();
    return future;
#endif
  }

};

/**
 * Factory functions for creating futures - host/device compatible
 */
template <typename... Ts>
__host__ __device__ Future<Ts...>* make_future() {
  return Future<Ts...>::make_future();
}

/**
 * Type trait to check if a type is a future pointer
 */
template <typename T>
struct is_future_ptr : std::false_type {};

template <typename... Ts>
struct is_future_ptr<Future<Ts...>*> : std::true_type {};

template <typename T>
struct is_future_ptr<Future<T>*> : std::true_type {};

template <>
struct is_future_ptr<Future<void>*> : std::true_type {};

template <typename T>
constexpr bool is_future_ptr_v = is_future_ptr<T>::value;

}  // namespace andes

#endif  // andes_FUTURE_CUH