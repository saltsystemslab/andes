#ifndef ANDES_LOCAL_VECTOR_WRAPPER_H
#define ANDES_LOCAL_VECTOR_WRAPPER_H

#include <cstdint>

extern "C" {
    // Basic LocalVector test - each thread generates multiples
    void test_local_vector_basic(int* result, size_t* result_size);
    
    // LocalVector with tuple elements - each thread generates pairs
    void test_local_vector_tuple_elements(int* result, size_t* result_size);

    //test that tries the vectors with a variable block size.
    void test_local_vector_block_size(int* result, size_t* result_size);

    //test local implementation - no shared
    void test_local_vector_one_thread(int* result, size_t* result_size);
}

#endif // ANDES_LOCAL_VECTOR_WRAPPER_H
