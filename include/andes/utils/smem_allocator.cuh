/**
 * @file smem_allocator.cuh
 * @brief Shared memory allocator for GPU tasks
 * 
 * Provides dynamic allocation within CUDA shared memory for task-local
 * data structures. Enables efficient per-block memory management.
 */

#ifndef SMEM_ALLOCATOR
#include <andes/utils/andes_assert.cuh>
#define SMEM_ALLOCATOR

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/log.cuh>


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
  template<typename Task_type>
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
    __device__ smem_allocator(uint32_t * shared_memory, uint32_t n_bytes_smem, uint32_t n_tasks_reserved){

      memory = shared_memory;

      //first thread in block
      if (threadIdx.x == 0){


        //main memory controller. 

        uint64_t n_task_bytes = n_tasks_reserved*sizeof(Task_type);

        //first 16 bytes reserved - after thah we have scratch for n_tasks_reserved.
        memory[0] = 16 + round_bytes_up(n_task_bytes);
        memory[1] = n_bytes_smem;
        memory[2] = 0;  
        memory[3] = n_tasks_reserved;

        andes_assert(memory[0] < memory[1], "Too many bytes requested: space needed is ", memory[0], " space reserved is ", memory[1], "\n");

      }

      

      //all threads must participate in sync.
      __syncthreads(); 

    }

    __device__ uint32_t get_n_tasks_reserved(){
      return memory[3];
    }


    //alignment to 16 bytes.
    __device__ void * allocate(uint32_t n_bytes){

      //16 byte alignment
      uint32_t n_bytes_adjusted = round_bytes_up(n_bytes);

      uint32_t reservation_start = atomicAdd(&memory[0], n_bytes_adjusted);

      andes_assert(reservation_start+n_bytes_adjusted <= memory[1], "Allocation of size ", n_bytes, " bleeds beyond supported size ", memory[1], "starting offset: ", reservation_start, "\n");

      //printf("Reservation start is %u, memory is %lx\n", reservation_start, memory);
      return (void *) &memory[reservation_start/4];


    }

    __device__ Task_type * get_tasks(){

      andes_assert(memory[3] != 0, "No space reserved for tasking\n");

      Task_type * task_array = (Task_type *) (memory+4);
      andes_assert(task_array != nullptr, "Bad task array\n");


      return  task_array;
    }

    //return actual # of stored tasks
    //either n_tasks or n_tasks_reserved.
    __device__ uint32_t get_n_tasks(){

      uint32_t min_tasks = (memory[2] < memory[3]) ? memory[2] : memory[3];

      return min_tasks;
    }

    __device__ bool write_task(Task_type my_task){
      uint32_t write_slot = atomicAdd(&memory[2], 1U);

      if (write_slot < memory[3]){
        Task_type * task_memory = (Task_type *) (memory+4);

        task_memory[write_slot] = my_task;

        return true;

      }

      return false;


    }
  };

}

#endif  // SMEM_ALLOCATOR