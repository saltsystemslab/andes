// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file global_allocator.cuh
 * @brief Global GPU memory allocator with optional poisoning + leak tracking.
 *
 * By default uses Gallatin for fast device-side allocation.
 * Define ANDES_USE_BUDDY_ALLOCATOR to swap in a toy buddy allocator
 * for benchmarking comparisons.
 *
 * Optional debug modes (independent, both opt-in):
 *   - ANDES_POISON       — wrap every allocation with red zones and trap on
 *                          out-of-bounds writes / use-after-free.
 *   - ANDES_TRACK_ALLOCS — record every live allocation in a managed-memory
 *                          hash table; report leaks at shutdown, tagged with
 *                          the call site (__FILE__:__LINE__) of each malloc.
 *
 * Both are debug-only: they are slow and (for tracking) memory-hungry, but
 * they do not require touching any caller of global_malloc/global_free —
 * the entry points below transparently route through the instrumented
 * variants when the corresponding macro is defined.
 *
 * Call-site capture: each malloc/free entry point takes optional `file` and
 * `line` parameters that default to `__builtin_FILE()` / `__builtin_LINE()`,
 * which the compiler evaluates at the call site. No preprocessor macros are
 * involved, so we don't collide with any other library that defines a
 * function named `global_malloc` (e.g. Gallatin itself).
 */

#ifndef ANDES_GLOBAL_ALLOCATOR
#define ANDES_GLOBAL_ALLOCATOR

// Canonical [[noreturn]] device trap — used by the poison/tracker abort paths
// below (both the buddy and gallatin branches). Included before the #ifdef split
// so it's visible regardless of allocator backend.
#include <andes/utils/flow_profile.cuh>
#include <andes/utils/device_trap.cuh>
#include <gpu_error/gpu_singleton.cuh>

namespace andes {
// Allocator generation: bumped by every init_global_allocator*(). Device-side
// caches that keep allocator memory across flows (e.g. the frontier spill
// reserve) record it and drop their pointers once the allocator has been torn
// down and re-created (its old pool is gone). One program-wide copy
// (gpu_singleton), read with allocator_generation::current().
struct allocator_generation {
    unsigned long long value;
    __device__ static unsigned long long current() { return gpu_error::gpu_singleton<allocator_generation>::instance().value; }
    __host__ static void bump() {
        allocator_generation g = gpu_error::gpu_singleton<allocator_generation>::read_instance();
        g.value += 1;
        gpu_error::gpu_singleton<allocator_generation>::write_instance(g);
    }
};
}  // namespace andes

#ifdef ANDES_USE_BUDDY_ALLOCATOR

#include <andes/utils/buddy_allocator.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <andes/utils/framework_registry.cuh>

#ifdef ANDES_TRACK_ALLOCS
#include <andes/utils/alloc_tracker.cuh>
#endif

namespace andes {

using global_allocator_type = BuddyAllocator;
using global_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*>;
using global_host_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*>;

// Forward declarations — drain helpers are defined further below.
__host__ inline void drain_framework_registry();
__host__ inline void destroy_framework_registry();

__host__ inline void init_global_allocator(uint64_t num_bytes, uint64_t /*seed*/, bool print_info=false){
  // See note on the gallatin variant: must be idempotent because each test
  // TU calls it through its own static guard.
  if (global_gallatin_singleton::read_instance() != nullptr) return;
printf("Init Buddy allocator\n");
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_gallatin_singleton::write_instance(local_copy);
  allocator_generation::bump();
  init_framework_registry();
#ifdef ANDES_TRACK_ALLOCS
  init_alloc_tracker(num_bytes);
#endif
}

__host__ inline void free_global_allocator(){
  drain_framework_registry();
  destroy_framework_registry();
#ifdef ANDES_TRACK_ALLOCS
  report_leaks();
  destroy_alloc_tracker();
#endif
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
  global_gallatin_singleton::write_instance(nullptr);
}

__device__ inline void* global_malloc(uint64_t num_bytes,
                                       const char* file = __builtin_FILE(),
                                       int line         = __builtin_LINE()) {
  void* p = global_gallatin_singleton::instance()->malloc(num_bytes);
#ifdef ANDES_TRACK_ALLOCS
  track_alloc(p, num_bytes, file, line);
#else
  (void)file; (void)line;
#endif
  return p;
}

__device__ inline void global_free(void* ptr,
                                    const char* file = __builtin_FILE(),
                                    int line         = __builtin_LINE()) {
  if (ptr == nullptr) return;
#ifdef ANDES_TRACK_ALLOCS
  track_free(ptr, file, line);
#else
  (void)file; (void)line;
#endif
  global_gallatin_singleton::instance()->free(ptr);
}

__host__ inline void print_global_stats(){
  // No-op for buddy allocator
}

__host__ inline void init_global_allocator_host(uint64_t num_bytes, uint64_t /*seed*/, bool print_info=true){
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_host_gallatin_singleton::write_instance(local_copy);
}

__host__ inline void free_global_allocator_host(){
  global_allocator_type* local_copy = global_host_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
  global_host_gallatin_singleton::write_instance(nullptr);
}

__device__ inline void* global_malloc_host(uint64_t num_bytes,
                                            const char* file = __builtin_FILE(),
                                            int line         = __builtin_LINE()) {
  void* p = global_host_gallatin_singleton::instance()->malloc(num_bytes);
#ifdef ANDES_TRACK_ALLOCS
  track_alloc(p, num_bytes, file, line);
#else
  (void)file; (void)line;
#endif
  return p;
}

__device__ inline void global_free_host(void* ptr,
                                         const char* file = __builtin_FILE(),
                                         int line         = __builtin_LINE()) {
  if (ptr == nullptr) return;
#ifdef ANDES_TRACK_ALLOCS
  track_free(ptr, file, line);
#else
  (void)file; (void)line;
#endif
  global_host_gallatin_singleton::instance()->free(ptr);
}

__host__ inline void print_global_stats_host(){}

__host__ inline void init_global_allocator_combined(uint64_t num_bytes, uint64_t host_bytes, uint64_t /*seed*/, bool print_info=true){
#ifdef ANDES_TRACK_ALLOCS
  init_alloc_tracker(num_bytes + host_bytes);
#endif
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_gallatin_singleton::write_instance(local_copy);
  allocator_generation::bump();
  global_allocator_type* local_copy_h = global_allocator_type::generate_on_device(host_bytes, print_info);
  global_host_gallatin_singleton::write_instance(local_copy_h);
}

__host__ inline void free_global_allocator_combined(){
#ifdef ANDES_TRACK_ALLOCS
  report_leaks();
  destroy_alloc_tracker();
#endif
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
  global_gallatin_singleton::write_instance(nullptr);
  global_allocator_type* local_copy_h = global_host_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy_h);
  global_host_gallatin_singleton::write_instance(nullptr);
}

__device__ inline void* global_malloc_combined(uint64_t num_bytes, bool on_host = false,
                                                const char* file = __builtin_FILE(),
                                                int line         = __builtin_LINE()) {
  return on_host ? global_malloc_host(num_bytes, file, line)
                 : global_malloc     (num_bytes, file, line);
}

__device__ inline void global_free_combined(void* ptr, bool on_host = false,
                                             const char* file = __builtin_FILE(),
                                             int line         = __builtin_LINE()) {
  if (on_host) global_free_host(ptr, file, line);
  else         global_free     (ptr, file, line);
}

__device__ inline void* global_malloc_fused(uint64_t num_bytes,
                                             const char* file = __builtin_FILE(),
                                             int line         = __builtin_LINE()) {
  return global_malloc(num_bytes, file, line);
}

__device__ inline void global_free_fused(void* ptr,
                                          const char* file = __builtin_FILE(),
                                          int line         = __builtin_LINE()) {
  global_free(ptr, file, line);
}

__host__ inline void print_global_stats_combined(){
  printf("Buddy Allocator (no detailed stats)\n");
}

__device__ inline void* global_malloc_poison(uint64_t bytes_needed){
  return global_malloc(bytes_needed);
}
__device__ inline bool global_check_poison(void* /*allocation*/){ return true; }
__device__ inline void global_free_poison(void* allocation){ global_free(allocation); }

__device__ inline bool is_global_allocator_init(){
  return global_gallatin_singleton::instance() != nullptr;
}
__device__ inline bool is_global_host_allocator_init(){
  return global_host_gallatin_singleton::instance() != nullptr;
}

namespace {
__global__ void framework_drain_kernel() {
  FrameworkAllocRegistry* reg = framework_registry_singleton::instance();
  if (reg == nullptr) return;
  unsigned long long tid    = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long n = reg->count > reg->capacity ? reg->capacity : reg->count;
  for (unsigned long long i = tid; i < n; i += stride) {
    void* p = reg->entries[i];
    if (p != nullptr) {
      global_gallatin_singleton::instance()->free(p);
      reg->entries[i] = nullptr;
    }
  }
  if (tid == 0) reg->count = 0;
}
}  // anonymous namespace

__host__ inline void drain_framework_registry() {
  FrameworkAllocRegistry* reg = framework_registry_singleton::read_instance();
  if (reg == nullptr || reg->count == 0) return;
  framework_drain_kernel<<<32, 256>>>();
  cudaDeviceSynchronize();
}

__host__ inline void destroy_framework_registry() {
  FrameworkAllocRegistry* reg = framework_registry_singleton::read_instance();
  if (reg == nullptr) return;
  cudaFree(reg->entries);
  cudaFree(reg);
  framework_registry_singleton::write_instance(nullptr);
}

}  // namespace andes

#else  // Default: Gallatin allocator

#include <gallatin/allocators/gallatin.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <andes/utils/framework_registry.cuh>

#ifdef ANDES_TRACK_ALLOCS
#include <andes/utils/alloc_tracker.cuh>
#endif

namespace andes {

// Gallatin geometry: <bytes per segment, smallest slice, largest slice>.
// Requests up to ANDES_GALLATIN_MIN_BYTES * 4096 are served from slices (fast
// under contention); larger ones take Gallatin's block path.
#ifndef ANDES_GALLATIN_SEGMENT_BYTES
#define ANDES_GALLATIN_SEGMENT_BYTES (16ULL*1024*1024)
#endif
#ifndef ANDES_GALLATIN_MIN_BYTES
#define ANDES_GALLATIN_MIN_BYTES 16ULL
#endif
#ifndef ANDES_GALLATIN_MAX_BYTES
#define ANDES_GALLATIN_MAX_BYTES 4096ULL
#endif
using global_allocator_type = gallatin::allocators::Gallatin<ANDES_GALLATIN_SEGMENT_BYTES, ANDES_GALLATIN_MIN_BYTES, ANDES_GALLATIN_MAX_BYTES>;

using global_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*>;
using global_host_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*>;

// =========================================================================
// Poison layout (active under ANDES_POISON)
// =========================================================================
//   [base+0  .. base+16)             head header  { user_size, total }
//   [base+16 .. base+32)             leading red zone   (16 B 0xCD)
//   [base+32 .. base+32+user_size)   user data          (returned ptr)
//   [base+32+user_size .. base+total-16)  trailing red zone (≥16+pad B 0xCD)
//   [base+total-16 .. base+total)    tail header  { user_size, total }
// =========================================================================

static constexpr uint64_t ANDES_POISON_HEAD_OFFSET    = 32;
static constexpr uint64_t ANDES_POISON_TAIL_OVERHEAD  = 32;
static constexpr uint64_t ANDES_POISON_TOTAL_OVERHEAD = 64;
static constexpr uint64_t ANDES_POISON_RED64          = 0xCDCDCDCDCDCDCDCDULL;
static constexpr uint8_t  ANDES_POISON_RED_BYTE       = 0xCD;
static constexpr uint64_t ANDES_POISON_FREE64         = 0xDFDFDFDFDFDFDFDFULL;
static constexpr uint8_t  ANDES_POISON_FREE_BYTE      = 0xDF;
static constexpr uint64_t ANDES_POISON_MAGIC          = 0xA15A15A1A15A15A1ULL;

struct AndesPoisonHeader {
    uint64_t user_size;
    uint64_t total_size;
};

__host__ inline void init_global_allocator(uint64_t num_bytes, uint64_t seed, bool print_info=false){
  // Idempotent: every TU that owns an executor wrapper calls this through
  // its own per-TU `ensure_allocator_initialized_*` guard, so without an
  // early-return we'd reinit Gallatin once per TU, leaking the prior
  // instance AND orphaning every entry in the framework registry (which
  // is keyed by pointers into the previous Gallatin's pool). The first
  // call wins; later calls are no-ops.
  if (global_gallatin_singleton::read_instance() != nullptr) return;

  // Fail loudly if the pool can't fit. Gallatin reserves the entire pool up
  // front, and an over-large request can hang inside the allocator rather than
  // return an error — so report it clearly here and leave the singleton null
  // (the Executor build guard reports the uninitialized allocator too).
  {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && num_bytes > free_bytes) {
      fprintf(stderr,
        "[andes] ERROR: requested a %.2f GiB device pool but only %.2f GiB of "
        "%.2f GiB is free on the GPU. Gallatin reserves the whole pool up front; "
        "pass a smaller size, e.g. `andes::scoped_runtime rt(<bytes>);` (the "
        "allocator still needs a multi-GiB pool to function).\n",
        num_bytes   / (double)(1ULL << 30),
        free_bytes  / (double)(1ULL << 30),
        total_bytes / (double)(1ULL << 30));
      return;
    }
  }

  printf("Init Gallatin\n");
  // Upstream gallatin (origin/main) dropped the seed parameter;
  // keep the wrapper signature stable but ignore it internally.
  (void)seed;
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_gallatin_singleton::write_instance(local_copy);
  allocator_generation::bump();
  init_framework_registry();
#ifdef ANDES_TRACK_ALLOCS
  init_alloc_tracker(num_bytes);
#endif
}

// Forward declarations — drain helpers are defined further below, after the
// poison helpers they need. free_global_allocator is also defined later.
__host__ inline void drain_framework_registry();
__host__ inline void destroy_framework_registry();
__host__ inline void free_global_allocator();

// -------------------------------------------------------------------------
// Raw allocator pass-through.
// -------------------------------------------------------------------------
// Out of line (within this translation unit): the allocator is large and called
// from many kernels; one compiled copy per TU instead of one inlined copy per
// call site. Same-TU calls keep working under per-kernel register caps
// (-maxrregcount / __launch_bounds__), unlike a separately compiled library;
// static (internal linkage) so nvlink never merges copies built under different
// register limits across translation units.
static __device__ __noinline__ void* _andes_raw_malloc(uint64_t num_bytes){
  return global_gallatin_singleton::instance()->malloc(num_bytes);
}
static __device__ __noinline__ void _andes_raw_free(void* ptr){
  global_gallatin_singleton::instance()->free(ptr);
}
static __device__ __noinline__ void* _andes_raw_malloc_host(uint64_t num_bytes){
  return global_host_gallatin_singleton::instance()->malloc(num_bytes);
}
static __device__ __noinline__ void _andes_raw_free_host(void* ptr){
  global_host_gallatin_singleton::instance()->free(ptr);
}

// -------------------------------------------------------------------------
// Poison helpers
// -------------------------------------------------------------------------
__device__ inline void _andes_fill_pattern(void* dst, uint64_t bytes, uint64_t pat64, uint8_t pat8){
  uint64_t addr = (uint64_t)dst;
  uint64_t end = addr + bytes;
  uint64_t a = (addr + 7) & ~uint64_t(7);
  uint64_t b = end & ~uint64_t(7);
  for (uint64_t i = addr; i < a && i < end; ++i) ((uint8_t*)i)[0] = pat8;
  for (uint64_t i = a; i < b; i += 8)            *(uint64_t*)i = pat64;
  for (uint64_t i = b; i < end; ++i)             ((uint8_t*)i)[0] = pat8;
}

__device__ inline bool _andes_check_pattern(const void* src, uint64_t bytes, uint8_t pat8){
  uint64_t addr = (uint64_t)src;
  uint64_t end = addr + bytes;
  uint64_t a = (addr + 7) & ~uint64_t(7);
  uint64_t b = end & ~uint64_t(7);
  uint64_t pat64 = 0;
  for (int i = 0; i < 8; ++i) pat64 |= ((uint64_t)pat8) << (i * 8);
  for (uint64_t i = addr; i < a && i < end; ++i) {
    if (((const uint8_t*)i)[0] != pat8) return false;
  }
  for (uint64_t i = a; i < b; i += 8) {
    if (*(const uint64_t*)i != pat64) return false;
  }
  for (uint64_t i = b; i < end; ++i) {
    if (((const uint8_t*)i)[0] != pat8) return false;
  }
  return true;
}

template <typename Alloc>
__device__ inline void* _andes_poison_malloc_on(Alloc* alloc, uint64_t user_size){
  uint64_t request = user_size + ANDES_POISON_TOTAL_OVERHEAD;
  uint64_t total   = alloc->get_allocated_size(request);
  if (total < request) total = request;
  void* base_v = alloc->malloc(request);
  if (base_v == nullptr) return nullptr;
  uint64_t base = (uint64_t)base_v;

  AndesPoisonHeader* h_head = (AndesPoisonHeader*)(base + 0);
  AndesPoisonHeader* h_tail = (AndesPoisonHeader*)(base + total - sizeof(AndesPoisonHeader));
  h_head->user_size  = user_size;
  h_head->total_size = total;
  h_tail->user_size  = user_size;
  h_tail->total_size = total;

  _andes_fill_pattern((void*)(base + sizeof(AndesPoisonHeader)),
                      ANDES_POISON_HEAD_OFFSET - sizeof(AndesPoisonHeader),
                      ANDES_POISON_RED64, ANDES_POISON_RED_BYTE);
  *(uint64_t*)(base + sizeof(AndesPoisonHeader)) = ANDES_POISON_MAGIC;

  uint64_t trail_byte_start = base + ANDES_POISON_HEAD_OFFSET + user_size;
  uint64_t trail_end        = base + total - sizeof(AndesPoisonHeader);
  if (trail_end > trail_byte_start) {
    _andes_fill_pattern((void*)trail_byte_start, trail_end - trail_byte_start,
                        ANDES_POISON_RED64, ANDES_POISON_RED_BYTE);
  }
  uint64_t trail_magic_at = (trail_byte_start + 7) & ~uint64_t(7);
  if (trail_end >= trail_magic_at + 8) {
    *(uint64_t*)trail_magic_at = ANDES_POISON_MAGIC;
  }

  return (void*)(base + ANDES_POISON_HEAD_OFFSET);
}

__device__ inline void _andes_check_poison(void* user_ptr){
  if (user_ptr == nullptr) {
    printf("[andes/poison] FATAL: check on nullptr\n");
    andes::device_trap();
  }
  uint64_t user = (uint64_t)user_ptr;
  uint64_t base = user - ANDES_POISON_HEAD_OFFSET;

  AndesPoisonHeader* h_head = (AndesPoisonHeader*)base;
  uint64_t user_size = h_head->user_size;
  uint64_t total     = h_head->total_size;

  if (total < user_size + ANDES_POISON_TOTAL_OVERHEAD) {
    printf("[andes/poison] FATAL: header corruption at user=%p (size=%llu total=%llu)\n",
           user_ptr, (unsigned long long)user_size, (unsigned long long)total);
    andes::device_trap();
  }

  AndesPoisonHeader* h_tail = (AndesPoisonHeader*)(base + total - sizeof(AndesPoisonHeader));
  if (h_tail->user_size != user_size || h_tail->total_size != total) {
    printf("[andes/poison] FATAL: tail header mismatch at user=%p\n", user_ptr);
    andes::device_trap();
  }

  uint64_t lead_magic = *(uint64_t*)(base + sizeof(AndesPoisonHeader));
  if (lead_magic != ANDES_POISON_MAGIC) {
    printf("[andes/poison] FATAL: leading red zone corrupted at user=%p\n", user_ptr);
    andes::device_trap();
  }
  if (!_andes_check_pattern((const void*)(base + sizeof(AndesPoisonHeader) + 8),
                            ANDES_POISON_HEAD_OFFSET - sizeof(AndesPoisonHeader) - 8,
                            ANDES_POISON_RED_BYTE)) {
    printf("[andes/poison] FATAL: leading red zone byte fill corrupted at user=%p\n", user_ptr);
    andes::device_trap();
  }

  uint64_t trail_byte_start = (uint64_t)user_ptr + user_size;
  uint64_t trail_end        = base + total - sizeof(AndesPoisonHeader);
  uint64_t trail_magic_at   = (trail_byte_start + 7) & ~uint64_t(7);

  if (trail_magic_at > trail_byte_start) {
    if (!_andes_check_pattern((const void*)trail_byte_start,
                              trail_magic_at - trail_byte_start,
                              ANDES_POISON_RED_BYTE)) {
      printf("[andes/poison] FATAL: trailing red zone corrupted (head) at user=%p\n", user_ptr);
      andes::device_trap();
    }
  }
  if (trail_end >= trail_magic_at + 8) {
    uint64_t tmagic = *(uint64_t*)trail_magic_at;
    if (tmagic != ANDES_POISON_MAGIC) {
      printf("[andes/poison] FATAL: trailing red zone corrupted at user=%p (size=%llu)\n",
             user_ptr, (unsigned long long)user_size);
      andes::device_trap();
    }
    if (!_andes_check_pattern((const void*)(trail_magic_at + 8),
                              trail_end - (trail_magic_at + 8),
                              ANDES_POISON_RED_BYTE)) {
      printf("[andes/poison] FATAL: trailing red zone corrupted (tail) at user=%p\n", user_ptr);
      andes::device_trap();
    }
  }
}

template <typename Alloc>
__device__ inline void _andes_poison_free_on(Alloc* alloc, void* user_ptr){
  _andes_check_poison(user_ptr);
  uint64_t user = (uint64_t)user_ptr;
  uint64_t base = user - ANDES_POISON_HEAD_OFFSET;
  AndesPoisonHeader* h_head = (AndesPoisonHeader*)base;
  uint64_t user_size = h_head->user_size;
  if (user_size > 0) {
    _andes_fill_pattern(user_ptr, user_size, ANDES_POISON_FREE64, ANDES_POISON_FREE_BYTE);
  }
  alloc->free((void*)base);
}

// =========================================================================
// Framework registry drain (defined after poison helpers, which it uses
// when ANDES_POISON is enabled).
// =========================================================================
namespace {
__global__ void framework_drain_kernel() {
  FrameworkAllocRegistry* reg = framework_registry_singleton::instance();
  if (reg == nullptr) return;
  unsigned long long tid    = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long n = reg->count > reg->capacity ? reg->capacity : reg->count;
  for (unsigned long long i = tid; i < n; i += stride) {
    void* p = reg->entries[i];
    if (p != nullptr) {
#ifdef ANDES_TRACK_ALLOCS
      track_free(p, "framework_registry_drain", 0);
#endif
#ifdef ANDES_POISON
      _andes_poison_free_on(global_gallatin_singleton::instance(), p);
#else
      _andes_raw_free(p);
#endif
      reg->entries[i] = nullptr;
    }
  }
  if (tid == 0) reg->count = 0;
}
}  // anonymous namespace

__host__ inline void drain_framework_registry() {
  FrameworkAllocRegistry* reg = framework_registry_singleton::read_instance();
  if (reg == nullptr || reg->count == 0) return;
  framework_drain_kernel<<<32, 256>>>();
  cudaDeviceSynchronize();
}

__host__ inline void destroy_framework_registry() {
  FrameworkAllocRegistry* reg = framework_registry_singleton::read_instance();
  if (reg == nullptr) return;
  cudaFree(reg->entries);
  cudaFree(reg);
  framework_registry_singleton::write_instance(nullptr);
}

__host__ inline void free_global_allocator(){
  // Drain framework allocations (TaskPath etc.) BEFORE the tracker reports,
  // so they don't show up as leaks.
  drain_framework_registry();
  destroy_framework_registry();
#ifdef ANDES_TRACK_ALLOCS
  report_leaks();
  destroy_alloc_tracker();
#endif
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
  // Clear the singleton so the idempotency guard in init_global_allocator
  // lets the next call (e.g. next GTest) reinitialize rather than reusing
  // the now-freed pointer.
  global_gallatin_singleton::write_instance(nullptr);
}

// =========================================================================
// Public entry points. file/line default to __builtin_FILE/__builtin_LINE,
// which evaluate at the call site — same effect as a function-like macro
// but namespace-respecting and free of preprocessor collisions.
// =========================================================================

#ifdef ANDES_PHASE3_TIMING
// Global counter of every successful global_malloc call. Read from the
// executor's per-round timing markers so we can attribute allocations to
// rounds. Initialized to 0 at allocator boot (see init_global_allocator).
__device__ inline unsigned long long andes_global_malloc_count = 0ULL;
__device__ inline unsigned long long andes_global_malloc_bytes = 0ULL;
#endif

__device__ inline void* global_malloc(uint64_t num_bytes,
                                       const char* file = __builtin_FILE(),
                                       int line         = __builtin_LINE()) {
#ifdef ANDES_POISON
  void* p = _andes_poison_malloc_on(global_gallatin_singleton::instance(), num_bytes);
#else
#ifdef ANDES_FLOW_PROFILE
  bool _fp_s = ::andes::fprof::in_submit(); bool _fp = _fp_s || ::andes::fprof::single_round(); unsigned long long _fp_t0 = _fp ? ::andes::fprof::now() : 0;
#endif
  void* p;
  { ANDES_FPROF_TT(TT_MALLOC); p = _andes_raw_malloc(num_bytes); }
#ifdef ANDES_FLOW_PROFILE
  if (_fp) { unsigned long long _dt = ::andes::fprof::now() - _fp_t0; uint32_t _r = ::andes::fprof::rr() % ::andes::fprof::RMAX;
    atomicAdd(&::andes::fprof::r_mal_ns[_r], _dt); atomicAdd(&::andes::fprof::r_mal_n[_r], 1ULL); ::andes::fprof::site_add(::andes::fprof::malloc_sites, file, line, _dt); if (_fp_s) { atomicAdd(&::andes::fprof::sub_mal_ns, _dt); atomicAdd(&::andes::fprof::sub_mal_n, 1ULL); } }
#endif
#endif
#ifdef ANDES_TRACK_ALLOCS
  track_alloc(p, num_bytes, file, line);
#else
  (void)file; (void)line;
#endif
#ifdef ANDES_PHASE3_TIMING
  if (p != nullptr) {
    atomicAdd(&andes_global_malloc_count, 1ULL);
    atomicAdd(&andes_global_malloc_bytes, (unsigned long long)num_bytes);
  }
#endif
  return p;
}

__device__ inline void global_free(void* ptr,
                                    const char* file = __builtin_FILE(),
                                    int line         = __builtin_LINE()) {
  if (ptr == nullptr) return;
#ifdef ANDES_TRACK_ALLOCS
  track_free(ptr, file, line);
#else
  (void)file; (void)line;
#endif
#ifdef ANDES_POISON
  _andes_poison_free_on(global_gallatin_singleton::instance(), ptr);
#else
#ifdef ANDES_FLOW_PROFILE
  bool _fp_s = ::andes::fprof::in_submit(); bool _fp = _fp_s || ::andes::fprof::single_round(); unsigned long long _fp_t0 = _fp ? ::andes::fprof::now() : 0;
#endif
  { ANDES_FPROF_TT(TT_FREE); _andes_raw_free(ptr); }
#ifdef ANDES_FLOW_PROFILE
  if (_fp) { unsigned long long _dt = ::andes::fprof::now() - _fp_t0; uint32_t _r = ::andes::fprof::rr() % ::andes::fprof::RMAX;
    atomicAdd(&::andes::fprof::r_free_ns[_r], _dt); atomicAdd(&::andes::fprof::r_free_n[_r], 1ULL); }
#endif
#endif
}

__host__ inline void print_global_stats(){
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  local_copy->print_info();
}

__host__ inline void init_global_allocator_host(uint64_t num_bytes, uint64_t seed, bool print_info=true){
  // Upstream gallatin (origin/main) dropped the seed parameter;
  // keep the wrapper signature stable but ignore it internally.
  (void)seed;
  global_allocator_type* local_copy = global_allocator_type::generate_on_device_host(num_bytes, print_info);
  global_host_gallatin_singleton::write_instance(local_copy);
}

__host__ inline void free_global_allocator_host(){
  global_allocator_type* local_copy = global_host_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
  global_host_gallatin_singleton::write_instance(nullptr);
}

__device__ inline void* global_malloc_host(uint64_t num_bytes,
                                            const char* file = __builtin_FILE(),
                                            int line         = __builtin_LINE()) {
#ifdef ANDES_POISON
  void* p = _andes_poison_malloc_on(global_host_gallatin_singleton::instance(), num_bytes);
#else
  void* p = _andes_raw_malloc_host(num_bytes);
#endif
#ifdef ANDES_TRACK_ALLOCS
  track_alloc(p, num_bytes, file, line);
#else
  (void)file; (void)line;
#endif
  return p;
}

__device__ inline void global_free_host(void* ptr,
                                         const char* file = __builtin_FILE(),
                                         int line         = __builtin_LINE()) {
  if (ptr == nullptr) return;
#ifdef ANDES_TRACK_ALLOCS
  track_free(ptr, file, line);
#else
  (void)file; (void)line;
#endif
#ifdef ANDES_POISON
  _andes_poison_free_on(global_host_gallatin_singleton::instance(), ptr);
#else
  _andes_raw_free_host(ptr);
#endif
}

__host__ inline void print_global_stats_host(){
  global_allocator_type* local_copy = global_host_gallatin_singleton::read_instance();
  local_copy->print_info();
}

__host__ inline void init_global_allocator_combined(uint64_t num_bytes, uint64_t host_bytes, uint64_t seed, bool print_info=true){
  printf("Init Gallatin\n");
  // Upstream gallatin (origin/main) dropped the seed parameter;
  // keep the wrapper signature stable but ignore it internally.
  (void)seed;
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_gallatin_singleton::write_instance(local_copy);
  allocator_generation::bump();
  global_allocator_type* local_copy_h = global_allocator_type::generate_on_device_host(host_bytes, print_info);
  global_host_gallatin_singleton::write_instance(local_copy_h);
  init_framework_registry();
#ifdef ANDES_TRACK_ALLOCS
  init_alloc_tracker(num_bytes + host_bytes);
#endif
}

__host__ inline void free_global_allocator_combined(){
  drain_framework_registry();
  destroy_framework_registry();
#ifdef ANDES_TRACK_ALLOCS
  report_leaks();
  destroy_alloc_tracker();
#endif
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
  global_gallatin_singleton::write_instance(nullptr);
  global_allocator_type* local_copy_h = global_host_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy_h);
  global_host_gallatin_singleton::write_instance(nullptr);
}

__device__ inline void* global_malloc_combined(uint64_t num_bytes, bool on_host = false,
                                                const char* file = __builtin_FILE(),
                                                int line         = __builtin_LINE()) {
  return on_host ? global_malloc_host(num_bytes, file, line)
                 : global_malloc     (num_bytes, file, line);
}

__device__ inline void global_free_combined(void* ptr, bool on_host = false,
                                             const char* file = __builtin_FILE(),
                                             int line         = __builtin_LINE()) {
  if (on_host) global_free_host(ptr, file, line);
  else         global_free     (ptr, file, line);
}

__device__ inline void* global_malloc_fused(uint64_t num_bytes,
                                             const char* file = __builtin_FILE(),
                                             int line         = __builtin_LINE()) {
  void* alloc = global_malloc(num_bytes, file, line);
  return alloc ? alloc : global_malloc_host(num_bytes, file, line);
}

__device__ inline void global_free_fused(void* ptr,
                                          const char* file = __builtin_FILE(),
                                          int line         = __builtin_LINE()) {
  if (ptr == nullptr) return;
  if (global_gallatin_singleton::instance()->owns_allocation(ptr)) global_free(ptr, file, line);
  else                                                              global_free_host(ptr, file, line);
}

__host__ inline void print_global_stats_combined(){
  printf("Device Allocator:\n");
  print_global_stats();
  printf("Host Allocator:\n");
  print_global_stats_host();
}

// -------------------------------------------------------------------------
// Legacy explicit-poison entry points.
// -------------------------------------------------------------------------
__device__ inline void* global_malloc_poison(uint64_t bytes_needed){
  return _andes_poison_malloc_on(global_gallatin_singleton::instance(), bytes_needed);
}
__device__ inline bool global_check_poison(void* allocation){
  if (allocation == nullptr) return false;
  _andes_check_poison(allocation);
  return true;
}
__device__ inline void global_free_poison(void* allocation){
  if (allocation == nullptr) return;
  _andes_poison_free_on(global_gallatin_singleton::instance(), allocation);
}

__device__ inline bool is_global_allocator_init(){
  return global_gallatin_singleton::instance() != nullptr;
}
__device__ inline bool is_global_host_allocator_init(){
  return global_host_gallatin_singleton::instance() != nullptr;
}

}  // namespace andes

#endif  // ANDES_USE_BUDDY_ALLOCATOR

#endif  // ANDES_GLOBAL_ALLOCATOR
