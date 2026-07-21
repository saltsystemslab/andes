// Single translation unit for Gallatin allocator host functions.
// Only this file instantiates the Gallatin boot/singleton kernels,
// eliminating duplicate-kernel warnings when linking multiple .cu TUs.

#include <andes/utils/global_allocator.cuh>

// Binary-wide guard. Each per-TU `ensure_allocator_initialized*` helper has
// its own static-bool that prevents repeat calls from within that TU, but
// since multiple TUs each have their own static bool they may each call the
// init helper once. Gallatin's init checks `singleton != nullptr` and bails
// early — this guard provides an additional barrier at the C-linkage layer
// to make multi-TU test binaries unambiguous.
static bool s_test_allocator_initialized = false;

void andes_test_init_global_allocator(uint64_t num_bytes, uint64_t seed, bool print_info) {
    if (s_test_allocator_initialized) return;
    andes::init_global_allocator(num_bytes, seed, print_info);
    s_test_allocator_initialized = true;
}

void andes_test_init_global_allocator_managed(uint64_t num_bytes, uint64_t seed, bool print_info) {
    if (s_test_allocator_initialized) return;
    andes::init_global_allocator_managed(num_bytes, seed, print_info);
    s_test_allocator_initialized = true;
}

void andes_test_init_global_allocator_combined(uint64_t device_bytes, uint64_t host_bytes, uint64_t seed, bool print_info) {
    if (s_test_allocator_initialized) return;
    andes::init_global_allocator_combined(device_bytes, host_bytes, seed, print_info);
    s_test_allocator_initialized = true;
}

void andes_test_free_global_allocator() {
    andes::free_global_allocator();
    s_test_allocator_initialized = false;
}
