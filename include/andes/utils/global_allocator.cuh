/**
 * @file global_allocator.cuh
 * @brief Global GPU memory allocator
 * 
 * By default uses Gallatin for fast device-side allocation.
 * Define ANDES_USE_BUDDY_ALLOCATOR to swap in a toy buddy allocator
 * for benchmarking comparisons.
 */

#ifndef ANDES_GLOBAL_ALLOCATOR
#define ANDES_GLOBAL_ALLOCATOR

#ifdef ANDES_USE_BUDDY_ALLOCATOR

#include <andes/utils/buddy_allocator.cuh>
#include <gpu_error/gpu_singleton.cuh>

namespace andes {

using global_allocator_type = BuddyAllocator;
using global_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*, 0>;
using global_host_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*, 1>;

__host__ inline void init_global_allocator(uint64_t num_bytes, uint64_t /*seed*/, bool print_info=false, bool /*running_calloc*/=false){
printf("Init Buddy allocator\n");
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_gallatin_singleton::write_instance(local_copy);
}

__host__ inline void free_global_allocator(){
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
}

__device__ inline void* global_malloc(uint64_t num_bytes){
  return global_gallatin_singleton::instance()->malloc(num_bytes);
}

__device__ inline void global_free(void* ptr){

  #ifdef ANDES_DEBUG
  if (!global_gallatin_singleton::instance()->owns_allocation(ptr)){
    printf("Freed allocation not owned by device.\n");
    asm volatile("trap;");
  }
  #endif

  global_gallatin_singleton::instance()->free(ptr);
}

__host__ inline void print_global_stats(){
  // No-op for buddy allocator
}

__host__ inline void init_global_allocator_host(uint64_t num_bytes, uint64_t seed, bool print_info=true, bool running_calloc=false){
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, print_info);
  global_host_gallatin_singleton::write_instance(local_copy);
}

__host__ inline void free_global_allocator_host(){
  global_allocator_type* local_copy = global_host_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
}

__device__ inline void* global_malloc_host(uint64_t num_bytes){
  return global_host_gallatin_singleton::instance()->malloc(num_bytes);
}

__device__ inline void global_free_host(void* ptr){
  global_host_gallatin_singleton::instance()->free(ptr);
}

__host__ inline void print_global_stats_host(){}

__host__ inline void init_global_allocator_combined(uint64_t num_bytes, uint64_t host_bytes, uint64_t seed, bool print_info=true, bool running_calloc=false){
  init_global_allocator(num_bytes, seed, print_info, running_calloc);
  init_global_allocator_host(host_bytes, seed, print_info, running_calloc);
}

__host__ inline void free_global_allocator_combined(){
  free_global_allocator();
  free_global_allocator_host();
}

__device__ inline void* global_malloc_combined(uint64_t num_bytes, bool on_host=false){
  return on_host ? global_malloc_host(num_bytes) : global_malloc(num_bytes);
}

__device__ inline void global_free_combined(void* ptr, bool on_host=false){
  if (on_host) global_free_host(ptr);
  else global_free(ptr);
}

__device__ inline void* global_malloc_fused(uint64_t num_bytes){
  return global_malloc(num_bytes);
}

__device__ inline void global_free_fused(void* ptr){
  global_free(ptr);
}

__host__ inline void print_global_stats_combined(){
  printf("Buddy Allocator (no detailed stats)\n");
}

__device__ inline void* global_malloc_poison(uint64_t bytes_needed){
  return global_malloc(bytes_needed);
}

__device__ inline bool global_check_poison(void* /*allocation*/){
  return true;
}

__device__ inline void global_free_poison(void* allocation){
  global_free(allocation);
}

__device__ inline bool is_global_allocator_init(){
  return global_gallatin_singleton::instance() != nullptr;
}

__device__ inline bool is_global_host_allocator_init(){
  return global_host_gallatin_singleton::instance() != nullptr;
}

__device__ inline bool is_host_allocation(void* ptr){
  return ptr != nullptr && !global_gallatin_singleton::instance()->owns_allocation(ptr);
}

__device__ inline void* unified_malloc(uint64_t num_bytes){
  void* alloc = global_malloc(num_bytes);
  if (alloc || !is_global_host_allocator_init()) return alloc;
  return global_malloc_host(num_bytes);
}

__device__ inline void unified_free(void* ptr){
  // Buddy allocator has no owns_allocation - assume device
  global_free(ptr);
}

}  // namespace andes

#else  // Default: Gallatin allocator

#include <gallatin/allocators/gallatin.cuh>
#include <gpu_error/gpu_singleton.cuh>

namespace andes {

using global_allocator_type = gallatin::allocators::Gallatin<16ULL*1024*1024, 16ULL, 4096ULL>;

using global_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*, 0>;
using global_host_gallatin_singleton = gpu_error::gpu_singleton<global_allocator_type*, 1>;

inline bool& host_allocator_initialized() {
  static bool initialized = false;
  return initialized;
}

/**
 * @brief Initialize global GPU allocator
 * 
 * @param num_bytes Total memory pool size in bytes
 * @param seed Random seed for allocator
 * @param print_info Whether to print allocator info
 * @param running_calloc Whether to zero-initialize allocations
 */
__host__ inline void init_global_allocator(uint64_t num_bytes, uint64_t seed, bool print_info=false, bool running_calloc=false){
  printf("Init Gallatin\n");
  global_allocator_type* local_copy = global_allocator_type::generate_on_device(num_bytes, seed, print_info, running_calloc);
  global_gallatin_singleton::write_instance(local_copy);
}

/**
 * @brief Free global GPU allocator
 */
__host__ inline void free_global_allocator(){
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
}

/**
 * @brief Allocate memory on GPU
 * 
 * @param num_bytes Number of bytes to allocate
 * @return Pointer to allocated memory, or nullptr on failure
 */
__device__ inline void* global_malloc(uint64_t num_bytes){
  return global_gallatin_singleton::instance()->malloc(num_bytes);
}

/**
 * @brief Free memory on GPU
 * 
 * @param ptr Pointer to free
 */
__device__ inline void global_free(void* ptr){
  global_gallatin_singleton::instance()->free(ptr);
}

/**
 * @brief Print allocator statistics
 */
__host__ inline void print_global_stats(){
  global_allocator_type* local_copy = global_gallatin_singleton::read_instance();
  local_copy->print_info();
}

__host__ inline void init_global_allocator_host(uint64_t num_bytes, uint64_t seed, bool print_info=true, bool running_calloc=false){
  global_allocator_type* local_copy = global_allocator_type::generate_on_device_host(num_bytes, seed, print_info, running_calloc);
  global_host_gallatin_singleton::write_instance(local_copy);
  host_allocator_initialized() = true;
}

__host__ inline void free_global_allocator_host(){
  global_allocator_type* local_copy = global_host_gallatin_singleton::read_instance();
  global_allocator_type::free_on_device(local_copy);
}

__device__ inline void* global_malloc_host(uint64_t num_bytes){
  return global_host_gallatin_singleton::instance()->malloc(num_bytes);
}

__device__ inline void global_free_host(void* ptr){
  global_host_gallatin_singleton::instance()->free(ptr);
}

__host__ inline void print_global_stats_host(){
  global_allocator_type* local_copy = global_host_gallatin_singleton::read_instance();
  local_copy->print_info();
}

__host__ inline void init_global_allocator_combined(uint64_t num_bytes, uint64_t host_bytes, uint64_t seed, bool print_info=true, bool running_calloc=false){
  init_global_allocator(num_bytes, seed, print_info, running_calloc);
  init_global_allocator_host(host_bytes, seed, print_info, running_calloc);
}

__host__ inline void free_global_allocator_combined(){
  free_global_allocator();
  free_global_allocator_host();
}

__device__ inline void* global_malloc_combined(uint64_t num_bytes, bool on_host=false){
  return on_host ? global_malloc_host(num_bytes) : global_malloc(num_bytes);
}

__device__ inline void global_free_combined(void* ptr, bool on_host=false){
  if (on_host) global_free_host(ptr);
  else global_free(ptr);
}

__device__ inline void* global_malloc_fused(uint64_t num_bytes){
  void* alloc = global_malloc(num_bytes);
  return alloc ? alloc : global_malloc_host(num_bytes);
}

__device__ inline void global_free_fused(void* ptr){
  if (global_gallatin_singleton::instance()->owns_allocation(ptr)) global_free(ptr);
  else global_free_host(ptr);
}

__host__ inline void print_global_stats_combined(){
  printf("Device Allocator:\n");
  print_global_stats();
  printf("Host Allocator:\n");
  print_global_stats_host();
}

__device__ inline void* global_malloc_poison(uint64_t bytes_needed){
  uint64_t extra_bytes = global_gallatin_singleton::instance()->get_allocated_size(bytes_needed+32) - (bytes_needed + 32);
  void* alloced_memory = global_gallatin_singleton::instance()->malloc(bytes_needed+32);
  uint64_t* poison_start = (uint64_t*) alloced_memory;
  uint64_t memory_as_bytes = (uint64_t) alloced_memory;
  uint64_t* poison_end = (uint64_t*) (memory_as_bytes + 16+bytes_needed+extra_bytes);
  char* memory_end = (char*) (memory_as_bytes + 16 + bytes_needed);
  for (uint64_t i = 0; i < extra_bytes; i++) memory_end[i] = (char) i;
  atomicExch((unsigned long long int*)&poison_start[0], bytes_needed);
  atomicExch((unsigned long long int*)&poison_start[1], extra_bytes);
  atomicExch((unsigned long long int*)&poison_end[0], bytes_needed);
  atomicExch((unsigned long long int*)&poison_end[1], extra_bytes);
  return (void*) (memory_as_bytes + 16);
}

__device__ inline bool global_check_poison(void* allocation){
  if (!allocation) { printf("Poison violated 0\n"); return false; }
  uint64_t alloc_as_bytes = (uint64_t) allocation;
  uint64_t* poison_start = (uint64_t*) (alloc_as_bytes-16);
  uint64_t bytes_needed = poison_start[0];
  uint64_t extra_bytes = poison_start[1];
  if ((bytes_needed + extra_bytes) % 16 != 0) { printf("Poison violated 1\n"); return false; }
  char* check_region = (char*) (alloc_as_bytes + bytes_needed);
  uint64_t* poison_end = (uint64_t*) (alloc_as_bytes + bytes_needed + extra_bytes);
  if (poison_end[0] != bytes_needed) { printf("Poison violated 2\n"); return false; }
  if (poison_end[1] != extra_bytes) { printf("Poison violated 3\n"); return false; }
  for (uint64_t i = 0; i < extra_bytes; i++){
    if (check_region[i] != (char) i) { printf("Poison 4 at %llu bytes after allocation\n", extra_bytes); return false; }
  }
  return true;
}

__device__ inline void global_free_poison(void* allocation){
  global_check_poison(allocation);
  uint64_t alloc_as_bytes = (uint64_t) allocation;
  uint64_t* poison_start = (uint64_t*) (alloc_as_bytes-16);
  global_free((void*) poison_start);
}

__device__ inline bool is_global_allocator_init(){
  return global_gallatin_singleton::instance() != nullptr;
}

__device__ inline bool is_global_host_allocator_init(){
  return global_host_gallatin_singleton::instance() != nullptr;
}

__device__ inline bool is_host_allocation(void* ptr){
  return ptr != nullptr && !global_gallatin_singleton::instance()->owns_allocation(ptr);
}

__device__ inline uint64_t global_device_capacity_bytes(){
  return global_gallatin_singleton::instance()->get_capacity_bytes();
}

__device__ inline void* unified_malloc(uint64_t num_bytes){
  void* alloc = global_malloc(num_bytes);
  if (alloc || !is_global_host_allocator_init()) return alloc;
  return global_malloc_host(num_bytes);
}

__device__ inline void unified_free(void* ptr){
  if (global_gallatin_singleton::instance()->owns_allocation(ptr)) global_free(ptr);
  else if (is_global_host_allocator_init()) global_free_host(ptr);
}

}  // namespace andes

#endif  // ANDES_USE_BUDDY_ALLOCATOR

#endif  // ANDES_GLOBAL_ALLOCATOR
