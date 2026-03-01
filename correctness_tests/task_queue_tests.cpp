#include <gtest/gtest.h>
#include "task_queue_wrapper.h"

class TaskQueueTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(TaskQueueTest, BulkEnqueueSingleBlock) {
    EXPECT_EQ(test_task_queue_bulk_enqueue_single_block(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkEnqueueMultipleBlocks) {
    EXPECT_EQ(test_task_queue_bulk_enqueue_multiple_blocks(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkEnqueuePartialBlock) {
    EXPECT_EQ(test_task_queue_bulk_enqueue_partial_block(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkEnqueueConcurrent) {
    EXPECT_EQ(test_task_queue_bulk_enqueue_concurrent(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelSingleBlock) {
    EXPECT_EQ(test_task_queue_bulk_parallel_single_block(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelMultipleBlocks) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multiple_blocks(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeBatch) {
    EXPECT_EQ(test_task_queue_bulk_parallel_large_batch(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeMultiBatch_1) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multi_round(1), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, NoMempoolSingleBlock) {
    EXPECT_EQ(test_task_queue_no_mempool_single_block(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, NoMempoolMultipleBlocks) {
    EXPECT_EQ(test_task_queue_no_mempool_multiple_blocks(), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeMultiBatch_10) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multi_round(10), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeMultiBatch_100) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multi_round(100), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeMultiBatch_63) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multi_round(63), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeMultiBatch_64) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multi_round(64), TEST_SUCCESS);
}

TEST_F(TaskQueueTest, BulkParallelLargeMultiBatch_65) {
    EXPECT_EQ(test_task_queue_bulk_parallel_multi_round(65), TEST_SUCCESS);
}