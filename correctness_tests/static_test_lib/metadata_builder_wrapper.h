#ifndef METADATA_BUILDER_WRAPPER_H
#define METADATA_BUILDER_WRAPPER_H

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

int test_segment_single_reduce();
int test_segment_double_reduce();
int test_segment_no_reduce();
int test_segment_add_metadata();
int test_segment_add_metadata_double();
int test_segment_no_metadata_added();
int test_full_pipeline();
int test_execute_with_metadata();
int test_debug_injection();

#endif
