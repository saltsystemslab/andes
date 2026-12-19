#pragma once
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif
int test_sort_scale_default(uint64_t n, uint64_t pool_bytes);
int test_sort_scale_big(uint64_t n, uint64_t pool_bytes);
#ifdef __cplusplus
}
#endif
