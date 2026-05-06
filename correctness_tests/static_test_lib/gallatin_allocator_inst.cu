// Single translation unit for Gallatin allocator host functions.
// Only this file instantiates the Gallatin boot/singleton kernels,
// eliminating duplicate-kernel warnings when linking multiple .cu TUs.

#include <andes/utils/global_allocator.cuh>

void andes_test_init_global_allocator(uint64_t num_bytes, uint64_t seed, bool print_info, bool running_calloc) {
    andes::init_global_allocator(num_bytes, seed, print_info, running_calloc);
}

void andes_test_free_global_allocator() {
    andes::free_global_allocator();
}

void andes_test_init_global_allocator_host(uint64_t num_bytes, uint64_t seed, bool print_info, bool running_calloc) {
    andes::init_global_allocator_host(num_bytes, seed, print_info, running_calloc);
}

void andes_test_free_global_allocator_host() {
    andes::free_global_allocator_host();
}
