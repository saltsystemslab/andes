#ifndef INLINE_OPTIMIZATION_WRAPPER_H
#define INLINE_OPTIMIZATION_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Tests for the for_each Group 0 inline optimization.
// Each test exercises a specific call site of the inline fast path.

// Trait sanity checks (host-side, just compile-time).
int test_inline_trait_for_each_first();
int test_inline_trait_transform_first();
int test_inline_trait_block_size_gt_one();

// .may_smem_alloc() opt-out tag disables first_group_inline_safe.
int test_inline_trait_may_smem_alloc_opt_out();
int test_inline_trait_may_smem_alloc_fallback_runs();

// Main-flow inline path (FinalizedFlowWithResult / submit_with_future_kernel).
int test_main_flow_inline_for_each_reduce();

// Subflow inline path (SUBFLOW handler in task.cuh).
int test_subflow_inline_for_each_reduce();

// While-body inline path (WHILE_BODY handler in task.cuh).
int test_while_body_inline_for_each();

// Fallback path: Group 0 does NOT end with for_each — must still be correct.
int test_fallback_transform_first();

// Device-side flow::submit() inline path (T2).
int test_device_flow_submit_inline_for_each();

// DeviceFinalizedFlow::submit_with_future inline path (T3).
int test_device_finalize_inline_for_each();

#endif // INLINE_OPTIMIZATION_WRAPPER_H
