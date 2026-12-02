#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

int test_sort_keyfn_desc(uint64_t n);
int test_sort_keyfn_by(uint64_t n);
int test_sort_keyfn_filtered(uint64_t n);
int test_sort_auto_close(uint64_t n);
int test_top_k(uint64_t n, uint64_t k);
int test_top_k_key(uint64_t n, uint64_t k);
int test_sort_cmp_u32(uint64_t n);
int test_sort_cmp_filtered(uint64_t n);
int test_sort_cmp_tuple(uint64_t n);
int test_chain_rbk_top_k(uint64_t n, uint64_t k);
int test_chain_rbk_sort(uint64_t n);
int test_chain_sort_scan(uint64_t n);
int test_chain_rbk_reduce(uint64_t n);
int test_chain_top_k_product(uint64_t n);
int test_chain_long_lambda(uint64_t n);

#ifdef __cplusplus
}
#endif
