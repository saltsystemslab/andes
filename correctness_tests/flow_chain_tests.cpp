#include <gtest/gtest.h>
#include "andes_flow_wrapper.h"

// Test fixture to initialize andes system
class FlowChainTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        // Initialize andes system once for all tests
        ASSERT_TRUE(andes_init());
    }
    
    static void TearDownTestSuite() {
        // Close andes system at end of all tests
        andes_close();
    }
    
    void SetUp() override {
        // Initialize allocator before each test
        init_flow_allocator();
    }
    
    void TearDown() override {
        // Cleanup allocator after each test
        cleanup_flow_allocator();
    }
};

TEST_F(FlowChainTest, FunctionHolderZeroSize) {
    EXPECT_EQ(test_function_holder_zero_size(), 1);
}

TEST_F(FlowChainTest, FunctionHolderCall) {
    EXPECT_EQ(test_function_holder_call(), 1);
}

TEST_F(FlowChainTest, FunctionHolderConstexprProperties) {
    EXPECT_EQ(test_function_holder_constexpr_properties(), 1);
}

TEST_F(FlowChainTest, FlowBasicCreation) {
    EXPECT_EQ(test_flow_basic_creation(), 1);
}

TEST_F(FlowChainTest, LambdaHolderApply) {
    EXPECT_EQ(test_lambda_holder_apply(), 1);
}

TEST_F(FlowChainTest, FlowTwoTransformsChain) {
    EXPECT_EQ(test_flow_two_transforms_chain(), 1);
}

TEST_F(FlowChainTest, FusionAllTrue) {
    EXPECT_EQ(test_fusion_all_true(), 1);
}

TEST_F(FlowChainTest, FusionTrueAndFalse) {
    EXPECT_EQ(test_fusion_true_and_false(), 1);
}

TEST_F(FlowChainTest, FusionAllFalse) {
    EXPECT_EQ(test_fusion_all_false(), 1);
}

TEST_F(FlowChainTest, FusionBreakInMiddle) {
    EXPECT_EQ(test_fusion_break_in_middle(), 1);
}

TEST_F(FlowChainTest, FusionVariety) {
    EXPECT_EQ(test_fusion_variety(), 1);
}

// Edge Case Tests
TEST_F(FlowChainTest, FusionEmptyChain) {
    EXPECT_EQ(test_fusion_empty_chain(), 1);
}

TEST_F(FlowChainTest, FusionSingleTrue) {
    EXPECT_EQ(test_fusion_single_true(), 1);
}

TEST_F(FlowChainTest, FusionSingleFalse) {
    EXPECT_EQ(test_fusion_single_false(), 1);
}

TEST_F(FlowChainTest, FusionStartsWithFalse) {
    EXPECT_EQ(test_fusion_starts_with_false(), 1);
}

TEST_F(FlowChainTest, FusionAlternating) {
    EXPECT_EQ(test_fusion_alternating(), 1);
}

TEST_F(FlowChainTest, LambdaWithContext) {
    EXPECT_EQ(test_lambda_with_context(), 1);
}

TEST_F(FlowChainTest, EvaluatorSingleTransform) {
    EXPECT_EQ(test_evaluator_single_transform(), 1);
}

TEST_F(FlowChainTest, EvaluatorTwoTransforms) {
    EXPECT_EQ(test_evaluator_two_transforms(), 1);
}

TEST_F(FlowChainTest, EvaluatorFilterPass) {
    EXPECT_EQ(test_evaluator_filter_pass(), 1);
}

TEST_F(FlowChainTest, EvaluatorFilterFail) {
    EXPECT_EQ(test_evaluator_filter_fail(), 1);
}

TEST_F(FlowChainTest, LambdaHolderDeviceCopy) {
    EXPECT_EQ(test_lambda_holder_device_copy(), 1);
}

TEST_F(FlowChainTest, MinimalLambdaContext) {
    EXPECT_EQ(test_minimal_lambda_context(), 1);
}

TEST_F(FlowChainTest, CudaTupleHoldersDeviceCopy) {
    EXPECT_EQ(test_cudatuple_holders_device_copy(), 1);
}

TEST_F(FlowChainTest, CudaTupleMultipleHoldersDeviceCopy) {
    EXPECT_EQ(test_cudatuple_multiple_holders_device_copy(), 1);
}

TEST_F(FlowChainTest, HolderChainDeviceCopy) {
    EXPECT_EQ(test_holder_chain_device_copy(), 1);
}

TEST_F(FlowChainTest, ArgPackDeviceCopy) {
    EXPECT_EQ(test_argpack_device_copy(), 1);
}

TEST_F(FlowChainTest, CombinedHolderChainArgPackCopy) {
    EXPECT_EQ(test_combined_holderchain_argpack_copy(), 1);
}

TEST_F(FlowChainTest, SimpleFlowTaskDeviceCopy) {
    EXPECT_EQ(test_simple_flow_task_device_copy(), 1);
}

TEST_F(FlowChainTest, FlowTaskByValue) {
    EXPECT_EQ(test_flow_task_by_value(), 1);
}

TEST_F(FlowChainTest, FlowTaskCopyToDeviceMethod) {
    EXPECT_EQ(test_flow_task_copy_to_device_method(), 1);
}

TEST_F(FlowChainTest, FlowTaskExpandingArgPack) {
    EXPECT_EQ(test_flow_task_expanding_argpack(), 1);
}

TEST_F(FlowChainTest, FlowTaskExpandingArgPackFilterFail) {
    EXPECT_EQ(test_flow_task_expanding_argpack_filter_fail(), 1);
}

TEST_F(FlowChainTest, TaskPathCreation) {
    EXPECT_EQ(test_task_path_creation(), 1);
}

TEST_F(FlowChainTest, TaskPathMultiStep) {
    EXPECT_EQ(test_task_path_multi_step(), 1);
}


TEST_F(FlowChainTest, FlowTaskBasicExecution) {
    EXPECT_EQ(test_flow_task_basic_execution(), 1);
}

TEST_F(FlowChainTest, AutoWrapChain) {
    EXPECT_EQ(test_auto_wrap_chain(), 1);
}

TEST_F(FlowChainTest, FlowTaskTransformChain) {
    EXPECT_EQ(test_flow_task_transform_chain(), 1);
}

TEST_F(FlowChainTest, FlowTaskFilterEarlyTermination) {
    EXPECT_EQ(test_flow_task_filter_early_termination(), 1);
}

TEST_F(FlowChainTest, FlowTaskMixedOperations) {
    EXPECT_EQ(test_flow_task_mixed_operations(), 1);
}

TEST_F(FlowChainTest, FlowTaskDeviceCopy) {
    EXPECT_EQ(test_flow_task_device_copy(), 1);
}

TEST_F(FlowChainTest, TaskPathSequentialExecution) {
    EXPECT_EQ(test_task_path_sequential_execution(), 1);
}