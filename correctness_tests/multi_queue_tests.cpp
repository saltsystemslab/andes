#include <gtest/gtest.h>
#include "multi_queue_wrapper.h"

// Test fixture for MultiQueue tests
class MultiQueueTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Any setup needed before each test
    }
    
    void TearDown() override {
        // Any cleanup needed after each test
    }
};

TEST_F(MultiQueueTest, BasicCreation) {
    EXPECT_EQ(test_multi_queue_creation(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, EnqueueSingleTask) {
    EXPECT_EQ(test_multi_queue_enqueue_single(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, EnqueueMultipleTasks) {
    EXPECT_EQ(test_multi_queue_enqueue_multiple(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, ReadTaskById) {
    EXPECT_EQ(test_multi_queue_read_task(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, MultipleQueuesThreadCounts) {
    EXPECT_EQ(test_multi_queue_thread_counts(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, LargeScale) {
    EXPECT_EQ(test_multi_queue_large_scale(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, ConcurrentAccess) {
    EXPECT_EQ(test_multi_queue_concurrent_access(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, EdgeCaseMinimalConfiguration) {
    EXPECT_EQ(test_multi_queue_minimal_config(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, MemoryPoolSharing) {
    EXPECT_EQ(test_multi_queue_memory_pool_sharing(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, QueueSelectionRouting) {
    EXPECT_EQ(test_queue_selection_routing(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, StressTest500K) {
    EXPECT_EQ(test_multi_queue_stress_500k(), TEST_SUCCESS);
}

TEST_F(MultiQueueTest, MemoryRecycling) {
    EXPECT_EQ(test_multi_queue_memory_recycling(), TEST_SUCCESS);
}
