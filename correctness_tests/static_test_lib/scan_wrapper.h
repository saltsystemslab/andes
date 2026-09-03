#ifndef SCAN_WRAPPER_H
#define SCAN_WRAPPER_H

// Prefix-scan primitives (andes::inclusive_scan / exclusive_scan over
// device_buffer<T>, CUB-backed). Each returns 1 on success, 0 on failure.
extern "C" {
    int test_scan_inclusive_basic();
    int test_scan_exclusive_basic();
    int test_scan_inplace();
    int test_scan_custom_max();
    int test_scan_large();
}

#endif // SCAN_WRAPPER_H
