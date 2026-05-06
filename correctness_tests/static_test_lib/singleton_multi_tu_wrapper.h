#ifndef SINGLETON_MULTI_TU_WRAPPER_H
#define SINGLETON_MULTI_TU_WRAPPER_H

#include <cstdint>

// Payload used as the singleton's T. Defined here so both wrapper TUs and the
// gtest share the exact same gpu_singleton<test_singleton_payload>
// instantiation — that's what forces the duplicate-kernel scenario the test is
// guarding against.
struct test_singleton_payload {
    uint64_t a;
    uint64_t b;
};

// Implemented in singleton_multi_tu_wrapper_a.cu
void tu_a_write_singleton(test_singleton_payload value);
test_singleton_payload tu_a_read_singleton();

// Implemented in singleton_multi_tu_wrapper_b.cu
void tu_b_write_singleton(test_singleton_payload value);
test_singleton_payload tu_b_read_singleton();

#endif
