#ifndef CONCURRENT_VECTOR_WRAPPER_H
#define CONCURRENT_VECTOR_WRAPPER_H

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

int test_concurrent_vector_single_thread();
int test_concurrent_vector_multi_thread();
int test_concurrent_vector_growth();
int test_concurrent_vector_large_scale();

#endif // CONCURRENT_VECTOR_WRAPPER_H
