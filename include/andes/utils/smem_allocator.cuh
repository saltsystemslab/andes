/**
 * @file smem_allocator.cuh
 * @brief Shared memory allocator for GPU tasks
 * 
 * Provides dynamic allocation within CUDA shared memory for task-local
 * data structures. Enables efficient per-block memory management.
 */

#ifndef SMEM_ALLOCATOR
#define SMEM_ALLOCATOR

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/log.cuh>
#include <andes/utils/andes_assert.cuh>


#include <type_traits>

namespace andes {

  /**
   * @brief Shared memory allocator for GPU tasks
   * 
   * Manages dynamic allocation within CUDA shared memory. Provides
   * per-block memory allocation for task-local data structures.
   * 
   * @tparam Task_type Type of task using this allocator
   * 
   * @code
   * extern __shared__ uint32_t smem[];
   * smem_allocator<MyTask> alloc(smem, smem_size, num_tasks);
   * void* ptr = alloc.malloc(128);  // Allocate 128 bytes
   * @endcode
   */
  // Tag type selecting the no-__syncthreads constructor variant of smem_allocator.
  // The default constructor calls __syncthreads() in its body, which deadlocks if
  // it is reached by only some threads of a multi-thread block (e.g. by a
  // single-thread inline path inside a wider task).  Callers that know they are
  // single-thread and can NOT issue a block-wide sync use this tag instead.
  struct smem_allocator_no_sync_t {};
  inline constexpr smem_allocator_no_sync_t smem_allocator_no_sync{};

  // Tag selecting the null-sentinel constructor variant of smem_allocator.
  // Produces an allocator with memory == nullptr; allocate() asserts on it.
  // Used by inline Group 0 paths whose first_group_inline_safe trait guarantees
  // no holder ever calls ctx.allocate(), so the caller doesn't have to reserve
  // any __shared__ scratch just to satisfy run()'s allocator parameter.
  struct smem_allocator_null_t {};
  inline constexpr smem_allocator_null_t smem_allocator_null{};

  struct smem_allocator {

    uint32_t * memory;  ///< Pointer to shared memory


    /**
     * @brief Round bytes up to 16-byte alignment
     *
     * @param n_bytes Number of bytes
     * @return Aligned byte count
     */
    __device__ uint32_t round_bytes_up(uint32_t n_bytes){
      return ((n_bytes-1)/16+1)*16;
    }


    /**
     * @brief Get raw memory as uint64_t pointer
     *
     * @return Pointer to shared memory as uint64_t*
     */
    __device__ uint64_t * get_raw_memory_uint64(){
      return (uint64_t *) memory;
    }



    /**
     * @brief Construct shared memory allocator
     *
     * @param shared_memory Pointer to shared memory
     * @param n_bytes_smem Total shared memory size in bytes
     * @param n_tasks_reserved Number of tasks to reserve space for
     */
    __device__ smem_allocator(uint32_t * shared_memory, uint32_t n_bytes_smem){

      memory = shared_memory;

      //first thread in block
      if (threadIdx.x == 0){


        //main memory controller.

        //first 16 bytes reserved - after thah we have scratch for n_tasks_reserved.
        memory[0] = 16;
        memory[1] = n_bytes_smem;

        andes_assert(memory[0] <= memory[1], "Too many bytes requested: space needed is ", memory[0], " space reserved is ", memory[1], "\n");

      }


      //all threads must participate in sync.
      __syncthreads();

    }


    // Single-thread inline-path constructor: caller guarantees only one thread is
    // executing this code path, so the header init does not need a __syncthreads.
    // Used by inline Group 0 fast paths invoked from the middle of a wider task
    // where issuing a block-wide barrier would deadlock.
    __device__ smem_allocator(uint32_t * shared_memory, uint32_t n_bytes_smem,
                              smem_allocator_no_sync_t){
      memory = shared_memory;
      memory[0] = 16;
      memory[1] = n_bytes_smem;
      andes_assert(memory[0] <= memory[1],
                   "Too many bytes requested: space needed is ", memory[0],
                   " space reserved is ", memory[1], "\n");
    }


    // Null-sentinel constructor: produces an allocator with no backing storage.
    // run()'s context plumbing accepts it like any other smem_allocator, but any
    // attempt to allocate from it will trip the null check in allocate() below.
    // Cheaper than a real allocator: no __shared__ buffer, no header write, no
    // __syncthreads.  Use only when first_group_inline_safe guarantees the run
    // will not call ctx.allocate().
    __device__ smem_allocator(smem_allocator_null_t) : memory(nullptr) {}


    // True for a null-sentinel allocator (no backing storage). Callers on the
    // single-thread inline paths (ws_inline_wave / ws_inline_frontier) check this
    // before reset() because an inline-safe group is handed a null allocator.
    __device__ bool is_null() const { return memory == nullptr; }

    // Reset bump pointer without __syncthreads() — caller must sync externally.
    __device__ void reset(){
      memory[0] = 16;
    }

    // Check if any allocation was made (bump pointer moved past initial 16)
    __device__ bool was_used() const {
      return memory[0] > 16;
    }

    //alignment to 16 bytes.
    __device__ void * allocate(uint32_t n_bytes){

      // Fail fast if this is a null-sentinel allocator (constructed via
      // smem_allocator_null).  Reaching here means an inline-Group-0 holder
      // called ctx.allocate() despite the first_group_inline_safe trait — most
      // likely a for_each lambda that needs smem and forgot the opt-out.
      andes_assert(memory != nullptr,
                   "ctx.allocate(", n_bytes, ") called on a null smem_allocator. "
                   "If your for_each lambda allocates from smem, mark it with "
                   "for_each_builder(...).may_smem_alloc() to take the executor path.\n");

      //16 byte alignment
      uint32_t n_bytes_adjusted = round_bytes_up(n_bytes);
      uint32_t capacity = memory[1] - 16;  // usable space after header

      andes_assert(n_bytes_adjusted <= capacity, "Single allocation of size ", n_bytes, " exceeds total smem ", capacity, "\n");

      while (true) {
          uint32_t reservation_start = atomicAdd(&memory[0], n_bytes_adjusted);
          uint32_t offset = (reservation_start - 16) % capacity;

          // Check if this allocation fits without wrapping mid-allocation
          if (offset + n_bytes_adjusted <= capacity) {
              return (void *) &memory[(16 + offset) / 4];
          }

          // Allocation straddled the wrap boundary — retry
      }

    }

  };

}

#endif  // SMEM_ALLOCATOR