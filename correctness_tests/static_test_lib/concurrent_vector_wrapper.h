#ifndef CONCURRENT_VECTOR_WRAPPER_H
#define CONCURRENT_VECTOR_WRAPPER_H

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

int test_concurrent_vector_single_thread();
int test_concurrent_vector_multi_thread();
int test_concurrent_vector_growth();
int test_concurrent_vector_large_scale();

// Lanes of one warp push into three different vectors (tid % 3): each vector
// must end up with exactly its own values (warp aggregation groups by vector).
int test_concurrent_vector_mixed_vectors_per_warp();

// ~2M pushes across many levels: every value appears exactly once, slots dense.
int test_concurrent_vector_exact_contents();

// reserve(n) allocates every level up front; pushes then fill them exactly.
int test_concurrent_vector_reserve();

// Published vector: writers push_back_published() while readers in the same
// kernel scan the published prefix; no reader may ever see an unwritten slot
// (slots are poisoned before the run), and the final published size is exact.
int test_concurrent_vector_published_concurrent_readers();

#endif // CONCURRENT_VECTOR_WRAPPER_H
