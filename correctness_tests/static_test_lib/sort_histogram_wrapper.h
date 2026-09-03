#ifndef SORT_HISTOGRAM_WRAPPER_H
#define SORT_HISTOGRAM_WRAPPER_H

// CUB-backed sort + histogram primitives over device_buffer<T>.
// Each returns 1 on success, 0 on failure.
extern "C" {
    int test_sort_ascending();
    int test_sort_descending();
    int test_sort_inplace();
    int test_sort_pairs();
    int test_sort_large();
    int test_histogram_even_float();
    int test_histogram_range_int();
}

#endif // SORT_HISTOGRAM_WRAPPER_H
