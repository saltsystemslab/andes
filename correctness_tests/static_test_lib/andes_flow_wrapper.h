#ifndef andes_FLOW_WRAPPER_H
#define andes_FLOW_WRAPPER_H

/**
 * Initialize the andes system
 */
bool andes_init();

/**
 * Close the andes system
 */
void andes_close();

/**
 * Initialize flow allocator (per-test)
 */
void init_flow_allocator();

/**
 * Cleanup flow allocator (per-test)
 */
void cleanup_flow_allocator();


int test_function_holder_zero_size();
int test_function_holder_call();
int test_function_holder_constexpr_properties();
int test_flow_basic_creation();
int test_lambda_holder_apply();
int test_flow_two_transforms_chain();
int test_fusion_all_true();
int test_fusion_true_and_false();
int test_fusion_all_false();
int test_fusion_break_in_middle();
int test_fusion_variety();
int test_fusion_empty_chain();
int test_fusion_single_true();
int test_fusion_single_false();
int test_fusion_starts_with_false();
int test_fusion_alternating();
int test_fusion_no_fuse_isolates();
int test_fusion_no_fuse_not_terminator();
int test_fusion_no_fuse_idempotent();
int test_lambda_with_context();
int test_evaluator_single_transform();
int test_evaluator_two_transforms();
int test_evaluator_filter_pass();
int test_evaluator_filter_fail();
int test_lambda_holder_device_copy();
int test_cudatuple_holders_device_copy();
int test_cudatuple_multiple_holders_device_copy();
int test_holder_chain_device_copy();
int test_argpack_device_copy();
int test_combined_holderchain_argpack_copy();
int test_simple_flow_task_device_copy();
int test_auto_wrap_chain();
int test_minimal_lambda_context();

#endif  // andes_FLOW_WRAPPER_H
