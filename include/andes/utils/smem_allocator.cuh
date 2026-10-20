// SPDX-License-Identifier: BSD-3-Clause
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
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
// gpu_error/log.cuh is NOT included: Andes never uses the device log, and its
// non-template host helpers instantiate ~12k PTX lines of log-vector kernels
// in every translation unit. Include only what Andes uses from that chain.
#include <gallatin/allocators/alloc_utils.cuh>
#include <gallatin/allocators/global_allocator.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <string>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/device_trap.cuh>


#include <type_traits>

namespace andes {

  /**
   * @brief Shared memory allocator for GPU tasks
   *
   * Bump allocator over the kernel's dynamic shared memory region.
   *
   * ## Address space (why this stores an OFFSET, not a pointer)
   *
   * The executor invokes a task's run() through a function pointer
   * (GpuTaskBase::run_direct). An indirect call is an optimization barrier: if
   * the allocator carried its shared base as a POINTER VALUE across it, nvcc
   * could no longer prove the pointer lives in the shared window, and the
   * bump-pointer atomicAdd (plus every load/store through handed-out pointers)
   * degraded to a slow GENERIC atom/ld/st. (Verified in PTX: the atomic became
   * `atom.add.u32` instead of `atom.shared.add.u32`.)
   *
   * Fix: don't carry a shared pointer across the barrier. Store only a byte
   * OFFSET (an integer, immune to the barrier) and re-derive the base from the
   * `extern __shared__` DECLARATION at each point of use. A __shared__ decl is
   * always known-shared to nvcc, and `shared_base + integer_offset` stays in the
   * shared window, so the atomic lowers to a native `atom.shared.add.u32` and
   * handed-out pointers are shared-provable within the using scope — with no
   * inline PTX / __cvta.
   *
   * All callers construct this over the kernel's dynamic shared region (either
   * at its base, or at a fixed byte offset — e.g. the reduce path reserves some
   * scratch first), so base_off captures that offset correctly.
   *
   * @code
   * extern __shared__ uint32_t smem[];
   * smem_allocator alloc(smem, smem_size);
   * void* ptr = alloc.allocate(128);   // 128 bytes, 16B-aligned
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
  // Produces an allocator with no backing storage (capacity == 0); allocate()
  // asserts. Used by inline Group 0 paths whose first_group_inline_safe trait
  // guarantees no holder ever calls ctx.allocate(), so the caller doesn't have
  // to reserve any __shared__ scratch just to satisfy run()'s allocator param.
  struct smem_allocator_null_t {};
  inline constexpr smem_allocator_null_t smem_allocator_null{};

  // Out-of-line failure reporter for allocate() below. Kept __noinline__ and
  // separate from the (templated, widely-inlined) allocate() body on purpose:
  // inlining a variadic printf into every allocate() instantiation bloats
  // heavy-template translation units enough to tip nvcc's cudafe1 device-stub
  // generator over its limit (observed on sm_120: subflow / ctx_allocate TUs
  // failed to generate stubs for submit_with_future_kernel). One shared
  // out-of-line copy avoids that while still giving a clear device-side error.
  //
  // ANDES_SMEM_FAIL_NORETURN (default 0) selects how the reporter terminates:
  //   0: ordinary call ending in __trap().
  //   1: [[noreturn]] + device_trap() (__trap(); __builtin_unreachable()), so
  //      every call site is a control-flow terminator and callers need no ABI
  //      stack frame / caller-saved discipline around the cold call. That
  //      dropped the SSB block-close kernel 32->24 registers (STACK:40 gone;
  //      andes_database/TYPED_RUN_KERNEL_OPT.md, Lever 2) ...
  // ... but it is NOT free: on sm_120 it made prime_sieve_recurse 3.7x slower
  // (largest case 8.8 -> 32.3 ms, d4067), the same slowdown fcd9f67's inlined
  // reporter caused. Bisected to 13f0c4c and isolated to this one attribute
  // (andes_assert / global_allocator / alloc_tracker device_trap sites are
  // neutral). Default 0 keeps the hot allocate() paths fast; build with
  // -DANDES_SMEM_FAIL_NORETURN=1 for kernels that measure better with it.
#ifndef ANDES_SMEM_FAIL_NORETURN
#define ANDES_SMEM_FAIL_NORETURN 0
#endif
#if ANDES_SMEM_FAIL_NORETURN
#define ANDES_SMEM_FAIL_ATTR [[noreturn]]
#else
#define ANDES_SMEM_FAIL_ATTR
#endif
  ANDES_SMEM_FAIL_ATTR __device__ __noinline__ inline void smem_allocate_failed(uint32_t n_bytes,
                                                           uint32_t n_bytes_adjusted,
                                                           uint32_t capacity) {
      printf("[andes] ctx.allocate FAILED: requested %u bytes (16B-aligned: %u) "
             "but this block's shared-memory allocator has only %u usable bytes.\n"
             "  Fix: raise the executor's dynamic smem to >= %u bytes via "
             "Builder::smem_bytes(N) or generate_on_device(..., N). If a for_each "
             "lambda allocates from smem, also mark it .may_smem_alloc().\n",
             n_bytes, n_bytes_adjusted, capacity, n_bytes_adjusted + 16u);
#if ANDES_SMEM_FAIL_NORETURN
      device_trap();
#else
      __trap();
#endif
  }

  struct smem_allocator {

    uint32_t base_off;   ///< Byte offset of this allocator's region within the dynamic __shared__ region.
    uint32_t capacity;   ///< Usable bytes after the 16B header. 0 => no backing (null / smem too small).

    // The first 16 bytes of the region are a header; only the leading uint32_t
    // is used — the bump offset, which starts at 16 and is advanced atomically.
    // capacity is register-resident (a per-thread constant), so allocate()
    // touches shared memory only for the one atomic.

    // Re-derive this allocator's shared base from the extern __shared__
    // declaration. nvcc knows __andes_dyn_smem is shared, and shared + integer
    // offset stays shared, so pointers/atomics off shared_base() are
    // shared-provable even inside an indirectly-called run(). Must inline so the
    // provenance materializes at the use site.
    __device__ __forceinline__ uint8_t* shared_base() const {
      extern __shared__ uint32_t __andes_dyn_smem[];
      return reinterpret_cast<uint8_t*>(__andes_dyn_smem) + base_off;
    }

    /**
     * @brief Round bytes up to 16-byte alignment
     */
    __device__ uint32_t round_bytes_up(uint32_t n_bytes){
      return ((n_bytes-1)/16+1)*16;
    }

    /**
     * @brief Get raw memory as uint64_t pointer
     */
    __device__ uint64_t * get_raw_memory_uint64(){
      return reinterpret_cast<uint64_t *>(shared_base());
    }

    // Byte offset from the dynamic __shared__ base to `p`. Used to translate a
    // caller-supplied region pointer into the stored base_off.
    __device__ static uint32_t offset_of(const void* p){
      extern __shared__ uint32_t __andes_dyn_smem[];
      return static_cast<uint32_t>(reinterpret_cast<const char*>(p)
                                   - reinterpret_cast<const char*>(__andes_dyn_smem));
    }

    // Atomically advance the bump offset (the uint32_t at shared_base()[0]) by
    // n_bytes_adjusted, returning the previous value. Lowers to a native
    // atom.shared.add.u32 (see class note).
    __device__ uint32_t bump_reserve(uint32_t n_bytes_adjusted){
      return atomicAdd(reinterpret_cast<uint32_t*>(shared_base()), n_bytes_adjusted);
    }


    /**
     * @brief Construct shared memory allocator (block-wide).
     *
     * @param shared_memory Pointer into the kernel's extern __shared__ region
     * @param n_bytes_smem  Total shared memory available to this allocator, in bytes
     *
     * n_bytes_smem < 16 (notably 0) leaves no room for even the header, so the
     * allocator degrades to a null allocator (capacity == 0): allocate()
     * asserts, but the kernel boots and runs fine. This lets flows that never
     * call ctx.allocate() launch with zero dynamic shared memory. The
     * __syncthreads() is issued uniformly (n_bytes_smem is a kernel argument,
     * identical across the block) so the zero-smem path cannot deadlock.
     */
    __device__ smem_allocator(uint32_t * shared_memory, uint32_t n_bytes_smem){

      if (n_bytes_smem < 16u){
        base_off = 0u;
        capacity = 0u;
        __syncthreads();
        return;
      }

      base_off = offset_of(shared_memory);
      capacity = n_bytes_smem - 16u;

      // first thread in block initializes the bump offset (past the header).
      if (threadIdx.x == 0){
        *reinterpret_cast<uint32_t*>(shared_base()) = 16u;
      }

      //all threads must participate in sync.
      __syncthreads();

    }


    // Single-thread inline-path constructor: caller guarantees only one thread is
    // executing this code path, so the header init does not need a __syncthreads.
    __device__ smem_allocator(uint32_t * shared_memory, uint32_t n_bytes_smem,
                              smem_allocator_no_sync_t){
      if (n_bytes_smem < 16u){
        base_off = 0u;
        capacity = 0u;
        return;
      }
      base_off = offset_of(shared_memory);
      capacity = n_bytes_smem - 16u;
      *reinterpret_cast<uint32_t*>(shared_base()) = 16u;
    }


    // Null-sentinel constructor: no backing storage. allocate() trips the
    // capacity check below. Cheaper than a real allocator: no header write, no
    // sync.
    __device__ smem_allocator(smem_allocator_null_t) : base_off(0u), capacity(0u) {}


    // Reset bump pointer without __syncthreads() — caller must sync externally.
    // Null-safe so zero-smem (null) allocators are a no-op.
    __device__ void reset(){
      if (capacity != 0u) *reinterpret_cast<uint32_t*>(shared_base()) = 16u;
    }

    // Check if any allocation was made (bump pointer moved past initial 16).
    __device__ bool was_used() const {
      return capacity != 0u && *reinterpret_cast<const uint32_t*>(shared_base()) > 16u;
    }

    // 16-byte-aligned bump allocation. Returns a pointer into shared memory
    // (derived from the extern __shared__ decl, so shared-provable in scope).
    // Returns void* — the conventional allocator contract — so callers can
    // static_cast<T*>() the result (uint8_t* would force reinterpret_cast and
    // silently breaks direct callers that static_cast, e.g. det_reduce_join).
    __device__ void * allocate(uint32_t n_bytes){

      //16 byte alignment
      uint32_t n_bytes_adjusted = round_bytes_up(n_bytes);

      // Fail LOUDLY — in Release too — when the request can never be satisfied.
      // capacity==0 is a null / zero-smem allocator; n_bytes_adjusted>capacity
      // means the executor's reserved dynamic smem is too small for this op.
      // Without this the wrap-retry loop below spins FOREVER on an over-capacity
      // single allocation (the andes_assert form is compiled out in Release),
      // surfacing as a silent GPU hang. The reporter is out-of-line (see
      // smem_allocate_failed) to keep the variadic printf from bloating this
      // templated body past cudafe1's device-stub limit. Common trigger: a
      // reduce/aggregate over a wide value_type whose TILE*sizeof(value_type)
      // tile buffer exceeds the reserved smem (minus the 16B header).
      if (capacity == 0u || n_bytes_adjusted > capacity) {
          smem_allocate_failed(n_bytes, n_bytes_adjusted, capacity);
      }

      while (true) {
          uint32_t reservation_start = bump_reserve(n_bytes_adjusted);
          uint32_t offset = (reservation_start - 16u) % capacity;

          // Fits without straddling the wrap boundary — hand it out.
          if (offset + n_bytes_adjusted <= capacity) {
              return shared_base() + 16u + offset;
          }
          // Straddled the wrap — retry. Guaranteed to terminate since
          // n_bytes_adjusted <= capacity (checked above).
      }

    }

    // Team-collective allocation: one thread of `team` reserves n_bytes, every
    // member gets the same pointer. Broadcasts the integer OFFSET, not the
    // pointer, and re-derives shared_base() + offset on each thread, for the same
    // reason the allocator stores an offset (see class note): a pointer VALUE
    // sent through team.shfl() loses nvcc's shared provenance, so every
    // load/store/atomic through it lowered to generic LD/ST/ATOM (measured: zero
    // LDS/ATOMS in the SpGEMM typed kernels, and generic tile traffic in the
    // Cholesky waves). shared_base() + integer stays shared-provable once inlined
    // into the caller, so the team's smem traffic lowers to LDS/STS/ATOMS.
    template<typename Group>
    __device__ __forceinline__ void* allocate(uint32_t n_bytes, Group& team){
      uint32_t off = 0u;
      if (team.thread_rank() == 0) {
        off = static_cast<uint32_t>(static_cast<uint8_t*>(allocate(n_bytes)) - shared_base());
      }
      off = team.shfl(off, 0);
      return shared_base() + off;
    }

  };

}

#endif  // SMEM_ALLOCATOR
