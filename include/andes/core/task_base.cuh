/**
 * @file task_base.cuh
 * @brief Base class for all GPU tasks with dynamic dispatch support
 * 
 * Defines the interface that all tasks must implement for execution in the
 * andes task system. Provides virtual methods for runtime polymorphism.
 */

#ifndef andes_TASK_BASE_CUH
#define andes_TASK_BASE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/log.cuh>
#include <andes/utils/smem_allocator.cuh>

namespace andes {

// Forward declaration
struct ReducerMetadataBase;

/**
 * @brief Base class for all GPU tasks with dynamic dispatch
 * 
 * GpuTaskBase provides the interface that all tasks must implement. It supports
 * dynamic dispatch through virtual methods, thread mapping, and metadata management.
 * All concrete task types must inherit from this class.
 */
struct GpuTaskBase {

  uint32_t n_threads_in_task;  ///< Number of threads per task instance
  void* future_ptr;            ///< Pointer to future for result (propagated to child tasks)
  uint32_t block_size;         ///< Number of blocks for this task
  uint32_t tile_size;          ///< Number of tiles for this task
  ReducerMetadataBase* reducer_ptr;  ///< Pointer to reducer (if this task has a REDUCE/AGGREGATE operation)
  ReducerMetadataBase* parent_reducer_ptr;  ///< Parent's reducer to decrement when this task completes
  void* carry_ptr;             ///< Pointer to carried data (separate from reducer)
  bool is_first;               ///< True if the spawning thread was the designated "first"
  bool fast_reduce = false;    ///< True if this task supports fast-path reduce kernel

  /// Function pointer type for devirtualized run calls
  using run_fn_t = bool (*)(GpuTaskBase*, smem_allocator, uint32_t, uint64_t, uint32_t);

  /// Direct (non-virtual) run function pointer, set at construction by concrete task types
  run_fn_t run_direct;

  /**
   * @brief Construct a new GpuTaskBase
   * 
   * @param n_threads Number of threads per task instance
   * @param blocks Number of blocks for parallel execution
   * @param tiles Number of tiles for parallel execution
   */
  __host__ __device__ GpuTaskBase(uint32_t n_threads = 1, uint32_t blocks = 1, uint32_t tiles = 1) 
    : n_threads_in_task(n_threads), future_ptr(nullptr), block_size(blocks), tile_size(tiles), reducer_ptr(nullptr), parent_reducer_ptr(nullptr), carry_ptr(nullptr), is_first(false), fast_reduce(false), run_direct(nullptr) {}

  /**
   * @brief Execute one round of the task
   * 
   * @param round Current execution round
   * @param tid Thread ID within the task
   * @param block_id Block ID for parallel execution
   * @return true if task should continue, false if complete
   */
  virtual __device__ bool run(smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) = 0;
  
  /**
   * @brief Launch a custom typed kernel via CDP. Override in FlowTask for fast-reduce.
   */
  virtual __device__ void launch_custom_kernel(void* executor, uint32_t round, uint64_t n_logical_tasks, uint32_t n_blocks, uint32_t smem_bytes) {}

  /**
   * @brief Destroy the task and free resources
   */
  virtual __device__ void destroy() = 0;
  
  /**
   * @brief Check if all dependencies are satisfied
   * 
   * @return true if task is ready to execute, false otherwise
   */
  virtual __device__ bool ready() const = 0;
  
  /**
   * @brief Get total number of threads across all blocks
   * 
   * @return Total thread count
   */
  virtual __device__ uint64_t get_total_threads() const { return n_threads_in_task * block_size; }
  
  /**
   * @brief Map internal thread ID to logical thread ID
   * 
   * @param internal_tid Internal thread identifier
   * @return Logical thread ID
   */
  virtual __device__ uint64_t map_to_logical_tid(uint64_t internal_tid) const { 
    return (block_size == 1) ? internal_tid : (internal_tid / block_size); 
  }
  
  /**
   * @brief Map internal thread ID to block ID
   * 
   * @param internal_tid Internal thread identifier
   * @return Block ID
   */
  virtual __device__ uint64_t map_to_block_id(uint64_t internal_tid) const { 
    return (block_size == 1) ? 0 : (internal_tid % block_size); 
  }
  
  /**
   * @brief Set metadata pointer for a specific slot
   * 
   * @param slot Metadata slot index
   * @param ptr Pointer to metadata
   */
  virtual __device__ void set_metadata_slot(size_t slot, void* ptr) = 0;
  
  /**
   * @brief Get metadata pointer from a specific slot
   * 
   * @param slot Metadata slot index
   * @return Pointer to metadata
   */
  virtual __device__ void* get_metadata_slot(size_t slot) const = 0;

  /**
   * @brief Copy this task from host memory to device memory
   * 
   * Allocates device memory, copies the task, and frees the host original.
   * Used by the host queue drain path to move spilled tasks back to device.
   * 
   * @return Pointer to the new device-resident copy
   */
  virtual __device__ GpuTaskBase* copy_to_device() = 0;
};

} // namespace andes

#endif // andes_TASK_CUH
