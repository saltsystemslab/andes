#ifndef SEGMENTED_REDUCE_WRAPPER_H
#define SEGMENTED_REDUCE_WRAPPER_H

// CUB-backed per-segment reduction primitives over device_buffer<T>.
// Each returns 1 on success, 0 on failure.
extern "C" {
    int test_segmented_sum();
    int test_segmented_min();
    int test_segmented_max();
    int test_segmented_custom_product();
    int test_segmented_empty_segment();
}

#endif // SEGMENTED_REDUCE_WRAPPER_H
