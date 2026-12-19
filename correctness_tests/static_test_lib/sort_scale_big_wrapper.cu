// Sort scale test with the 64-bit-count (BIG) radix kernels forced at n >= 2^20,
// so they are exercised below 2^32 keys (the executor's current for_each ceiling).
#define ANDES_SORT_BIG_MIN (1ull << 20)
#define SCALE_NS sort_scale_big
#include "sort_scale_impl.cuh"
#include "sort_scale_wrapper.h"

extern "C" int test_sort_scale_big(uint64_t n, uint64_t pool_bytes) {
    return sort_scale_big::run(n, pool_bytes, "BIG kernels");
}
