#ifndef DEVICE_BUFFER_WRAPPER_H
#define DEVICE_BUFFER_WRAPPER_H

// Data-plane ergonomics: andes::device_buffer<T> host<->device transfer and the
// flow(...).run() one-call submit+launch+get convenience. Each returns 1 on
// success, 0 on failure (matches the carry_readd wrapper convention).
extern "C" {
    int test_device_buffer_roundtrip();     // to_device -> to_host equals input
    int test_device_buffer_move();          // move transfers ownership, source empty
    int test_device_buffer_fill_zero_resize();  // fill_zero + resize semantics
    int test_run_with_result();             // FinalizedFlowWithResult::run() returns value
    int test_run_fire_and_forget();         // FinalizedFlow::run() (void) side effects land
}

#endif // DEVICE_BUFFER_WRAPPER_H
