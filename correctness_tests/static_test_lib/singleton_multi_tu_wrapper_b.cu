#include "singleton_multi_tu_wrapper.h"

#include <gpu_error/gpu_singleton.cuh>

using singleton_t = gpu_error::gpu_singleton<test_singleton_payload>;

void tu_b_write_singleton(test_singleton_payload value) {
    singleton_t::write_instance(value);
}

test_singleton_payload tu_b_read_singleton() {
    return singleton_t::read_instance();
}
