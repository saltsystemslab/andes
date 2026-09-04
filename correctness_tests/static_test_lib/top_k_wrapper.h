#ifndef TOP_K_WRAPPER_H
#define TOP_K_WRAPPER_H

// Whole-array top-K / bottom-K over device_buffer<T>. 1 = pass, 0 = fail.
extern "C" {
    int test_top_k();
    int test_bottom_k();
    int test_top_k_pairs();
    int test_top_k_clamp();
}

#endif // TOP_K_WRAPPER_H
