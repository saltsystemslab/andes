// Declarations for the centralized Gallatin allocator init/free.
// Include this instead of global_allocator.cuh when you only need
// to call init/free from host code (avoids duplicate kernel instantiation).

#ifndef ANDES_TEST_GALLATIN_ALLOCATOR_INST_H
#define ANDES_TEST_GALLATIN_ALLOCATOR_INST_H

#include <cstdint>

void andes_test_init_global_allocator(uint64_t num_bytes, uint64_t seed, bool print_info = false, bool running_calloc = false);
void andes_test_free_global_allocator();

void andes_test_init_global_allocator_host(uint64_t num_bytes, uint64_t seed, bool print_info = false, bool running_calloc = false);
void andes_test_free_global_allocator_host();

#endif // ANDES_TEST_GALLATIN_ALLOCATOR_INST_H
