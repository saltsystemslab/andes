/**
 * @file andes_assert.cuh
 * @brief Lightweight device-side assertion system
 * 
 * Provides fast device-side assertions using andes global allocator.
 * No host memory or managed memory - pure device-side operation for
 * minimal overhead.
 */

#ifndef ANDES_ASSERT_CUH
#define ANDES_ASSERT_CUH

#include <andes/utils/global_allocator.cuh>

namespace andes {

/**
 * @brief Device malloc wrapper using andes allocator
 * 
 * @param n_bytes Number of bytes to allocate
 * @return Pointer to allocated device memory
 */
static __device__ inline void* andes_malloc(uint64_t n_bytes) {
    return andes::global_malloc(n_bytes);
}

/**
 * @brief Device free wrapper using andes allocator
 * 
 * @param ptr Pointer to free
 */
static __device__ inline void andes_free(void* ptr) {
    andes::global_free(ptr);
}

/**
 * @brief Simple CUDA string using andes allocator
 * 
 * Provides basic string functionality on the GPU without host memory.
 * Automatically manages memory through andes allocator.
 */
struct andes_custring {
    char* chars;      ///< Character array
    uint32_t length;  ///< String length

    /**
     * @brief Construct empty string
     */
    __device__ andes_custring() : chars(nullptr), length(0) {}

    /**
     * @brief Construct from C string
     * 
     * @param ext_string Null-terminated C string to copy
     */
    __device__ andes_custring(const char* ext_string) {
        length = 0;
        if (ext_string == nullptr) {
            chars = nullptr;
            return;
        }

        while (ext_string[length] != '\0') {
            length++;
        }

        chars = (char*)andes_malloc(length + 1);
        for (uint32_t i = 0; i < length; i++) {
            chars[i] = ext_string[i];
        }
        chars[length] = '\0';
    }

    /**
     * @brief Construct from integer (converts to string)
     * 
     * @param number Integer to convert to string
     */
    __device__ andes_custring(uint64_t number) {
        length = 0;
        uint64_t num_copy = number;

        if (number == 0) length++;

        while (num_copy != 0) {
            num_copy = num_copy / 10;
            length++;
        }

        chars = (char*)andes_malloc(length + 1);

        for (int i = length - 1; i >= 0; i--) {
            chars[i] = '0' + (number % 10);
            number = number / 10;
        }
        chars[length] = '\0';
    }

    __device__ andes_custring(void* ptr) : andes_custring((uint64_t)(uintptr_t)ptr) {}

    __device__ void release() {
        if (chars != nullptr) {
            andes_free(chars);
            chars = nullptr;
            length = 0;
        }
    }

    __device__ char* data() { return chars; }
    __device__ uint32_t get_len() { return length; }
};

// Combine two strings
__device__ inline andes_custring combine(andes_custring first, andes_custring second) {
    uint32_t combined_length = first.get_len() + second.get_len();
    char* new_string = (char*)andes_malloc(combined_length + 1);

    char* first_str = first.data();
    char* second_str = second.data();

    for (uint32_t i = 0; i < first.get_len(); i++) {
        new_string[i] = first_str[i];
    }

    for (uint32_t i = 0; i < second.get_len(); i++) {
        new_string[i + first.get_len()] = second_str[i];
    }

    new_string[combined_length] = '\0';

    first.release();
    second.release();

    andes_custring result;
    result.chars = new_string;
    result.length = combined_length;
    return result;
}

// Recursive string building
template<typename T>
__device__ inline andes_custring make_andes_string(T arg) {
    return andes_custring(arg);
}

template<typename T, typename... Args>
__device__ inline andes_custring make_andes_string(T first, Args... rest) {
    andes_custring first_str(first);
    andes_custring rest_str = make_andes_string(rest...);
    return combine(first_str, rest_str);
}

// Assertion that logs to device memory
template<typename... Args>
__device__ inline void print_andes_assertion(bool assertion, Args... all_args) {
    if (assertion) return;

    // Build error message
    andes_custring msg = make_andes_string(all_args...);
    
    // Print to stdout (will show in cuda-gdb)
    if (msg.chars != nullptr) {
        printf("%s\n", msg.chars);
    }
    
    // Don't release - let it stay in memory for debugging
    // msg.release();
    
    asm volatile("trap;");
}

} // namespace andes

#ifdef ANDES_DEBUG
#define andes_assert(BOOL_FLAG, ...) \
    andes::print_andes_assertion(BOOL_FLAG, "\033[1;31mAssertion failed in file ", \
                                 __FILE__, " at line ", __LINE__, ": ", \
                                 __VA_ARGS__, "\033[0m")
#else
#define andes_assert(BOOL_FLAG, ...) ((void)0)
#endif

// Always-on hard trap for alloc null checks and other critical invariants
// where silently dereferencing a stale pointer would be a worse failure
// mode than just halting the kernel. Use sparingly — this prints + traps
// even in Release.
#define andes_hard_assert(BOOL_FLAG, ...) \
    andes::print_andes_assertion(BOOL_FLAG, "\033[1;31mHard assert failed in file ", \
                                 __FILE__, " at line ", __LINE__, ": ", \
                                 __VA_ARGS__, "\033[0m")

#endif // ANDES_ASSERT_CUH
