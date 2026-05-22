#include <gtest/gtest.h>
#include "static_test_lib/task_executor_wrapper.h"
#include <iostream>

class TaskExecutorTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(TaskExecutorTest, BasicCreation) {
    EXPECT_EQ(test_task_executor_creation(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, BasicFree) {
    EXPECT_EQ(test_task_executor_free(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TaskExecution) {
    EXPECT_EQ(test_task_execution(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TaskExecutionDirect) {
    EXPECT_EQ(test_task_execution_direct(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, RecursiveTasks) {
    EXPECT_EQ(test_recursive_tasks(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, BenchmarkThroughput_Small) {
    float time_ms = benchmark_task_throughput(100, 10);
    ASSERT_GT(time_ms, 0.0f);
    std::cout << "Small throughput (100 tasks, 10 iters): " << time_ms << " ms/iter" << std::endl;
}

TEST_F(TaskExecutorTest, BenchmarkThroughput_Medium) {
    float time_ms = benchmark_task_throughput(1000, 10);
    ASSERT_GT(time_ms, 0.0f);
    std::cout << "Medium throughput (1000 tasks, 10 iters): " << time_ms << " ms/iter" << std::endl;
}

TEST_F(TaskExecutorTest, BenchmarkThroughput_Large) {
    float time_ms = benchmark_task_throughput(10000, 5);
    ASSERT_GT(time_ms, 0.0f);
    std::cout << "Large throughput (10000 tasks, 5 iters): " << time_ms << " ms/iter" << std::endl;
}

TEST_F(TaskExecutorTest, BenchmarkQueueScaling) {
    std::cout << "\nQueue Scaling Benchmark:" << std::endl;
    for (int multiplier = 1; multiplier <= 8; multiplier *= 2) {
        float time_ms = benchmark_queue_scaling(100, multiplier);
        ASSERT_GT(time_ms, 0.0f);
        std::cout << "  " << (100 * multiplier) << " tasks: " << time_ms << " ms" << std::endl;
    }
}

TEST_F(TaskExecutorTest, RecursiveStress_10M) {
    EXPECT_EQ(test_recursive_stress(10000000), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TwoThreadsOneTask) {
    EXPECT_EQ(test_large_task_launch(2U), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, OneThousandThreadsOneTask) {
    EXPECT_EQ(test_large_task_launch(1000U), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, OneMillionThreadsOneTask) {
    EXPECT_EQ(test_large_task_launch(1000000U), TEST_SUCCESS);
}


TEST_F(TaskExecutorTest, OneBillionThreadsOneTask) {
    EXPECT_EQ(test_large_task_launch(1000000000U), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TwoBillionThreadsOneTask) {
    EXPECT_EQ(test_large_task_launch(2000000000U), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TwoBillionAndChangeThreadsOneTask) {
    EXPECT_EQ(test_large_task_launch(2147483647U), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TaskPathExecution) {
    EXPECT_EQ(test_taskpath_execution(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, TaskPathWithTransform) {
    EXPECT_EQ(test_taskpath_with_transform(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowSubmit) {
    EXPECT_EQ(test_finalized_flow_submit(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowMultipleSubmissions) {
    EXPECT_EQ(test_finalized_flow_multiple_submissions(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowSimpleTransform) {
    EXPECT_EQ(test_finalized_flow_simple_transform(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowComplexChain) {
    EXPECT_EQ(test_finalized_flow_complex_chain(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowWithResultSingle) {
    EXPECT_EQ(test_finalized_flow_with_result_single(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowWithResultMultiple) {
    EXPECT_EQ(test_finalized_flow_with_result_multiple(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FinalizedFlowWithResultReuse) {
    EXPECT_EQ(test_finalized_flow_with_result_reuse(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, ExecutorDeferMechanism) {
    EXPECT_EQ(test_executor_defer_mechanism(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureChaining) {
    EXPECT_EQ(test_future_chaining(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureMultipleDependencies) {
    EXPECT_EQ(test_future_multiple_dependencies(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureMultiValueDependencies) {
    EXPECT_EQ(test_future_multi_value_dependencies(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureTripleValue) {
    EXPECT_EQ(test_future_triple_value(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureMixedValues) {
    EXPECT_EQ(test_future_mixed_values(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureTypeChain) {
    EXPECT_EQ(test_future_type_chain(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureTypeExpansion) {
    EXPECT_EQ(test_future_expansion(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, FutureDeferredHandle) {
    EXPECT_EQ(test_deferred_handle(), TEST_SUCCESS);
}


TEST_F(TaskExecutorTest, FutureLoopedHandle) {
    EXPECT_EQ(test_looped_handle(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, DeferredFree) {
    EXPECT_EQ(test_defer_free(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, DeferredVectorFree) {
    EXPECT_EQ(test_defer_free_vector(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, DoubleFanoutLargeDispatch) {
    EXPECT_EQ(test_double_fanout_large_dispatch(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, DoubleFanoutLargeDispatchDevirt) {
    EXPECT_EQ(test_double_fanout_large_dispatch_devirt(), TEST_SUCCESS);
}

TEST_F(TaskExecutorTest, DoubleFanoutLargeDispatchFastReduce) {
    EXPECT_EQ(test_double_fanout_large_dispatch_fast_reduce(), TEST_SUCCESS);
}


