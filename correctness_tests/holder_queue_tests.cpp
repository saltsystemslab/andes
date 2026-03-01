#include <gtest/gtest.h>
#include "holder_queue_wrapper.h"

class HolderQueueTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(HolderQueueTest, EnqueueActive) {
    EXPECT_EQ(test_holder_queue_enqueue_active(), TEST_SUCCESS);
}

TEST_F(HolderQueueTest, EnqueuePassive) {
    EXPECT_EQ(test_holder_queue_enqueue_passive(), TEST_SUCCESS);
}

TEST_F(HolderQueueTest, SwitchQueues) {
    EXPECT_EQ(test_holder_queue_switch_queues(), TEST_SUCCESS);
}

TEST_F(HolderQueueTest, Reset) {
    EXPECT_EQ(test_holder_queue_reset(), TEST_SUCCESS);
}
