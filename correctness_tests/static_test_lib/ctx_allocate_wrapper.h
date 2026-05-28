#ifndef CTX_ALLOCATE_WRAPPER_H
#define CTX_ALLOCATE_WRAPPER_H

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

int test_ctx_allocate_basic();
int test_ctx_allocate_multiple();
int test_ctx_allocate_scratch();
int test_ctx_reduce_block();
int test_ctx_scan_block();
int test_ctx_exclusive_scan_block();

#endif
