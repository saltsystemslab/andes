// Declarations for the centralized Gallatin allocator init/free.
// Include this instead of global_allocator.cuh when you only need
// to call init/free from host code (avoids duplicate kernel instantiation).

#ifndef ANDES_TEST_GALLATIN_ALLOCATOR_INST_H
#define ANDES_TEST_GALLATIN_ALLOCATOR_INST_H

#include <cstdint>

void andes_test_init_global_allocator(uint64_t num_bytes, uint64_t seed, bool print_info = false);
// Managed/UVM-backed boot (host-scale-out): the pool may exceed VRAM and spill
// to host RAM. Shares the free path with the device variant.
void andes_test_init_global_allocator_managed(uint64_t num_bytes, uint64_t seed, bool print_info = false);
// Two-tier boot: device_only pool (device_bytes, < VRAM) + pinned-host overflow
// pool (host_bytes). global_malloc spills device->host on exhaustion.
void andes_test_init_global_allocator_combined(uint64_t device_bytes, uint64_t host_bytes, uint64_t seed, bool print_info = false);
void andes_test_free_global_allocator();

#endif // ANDES_TEST_GALLATIN_ALLOCATOR_INST_H
