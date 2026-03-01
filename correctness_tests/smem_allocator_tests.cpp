#include <gtest/gtest.h>
#include "static_test_lib/smem_allocator_wrapper.h"

class SmemAllocatorTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_TRUE(andes_init());
    }
    
    static void TearDownTestSuite() {
        andes_close();
    }
};

TEST_F(SmemAllocatorTest, BasicInitialization) {
    EXPECT_EQ(test_smem_init(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, SingleAllocation) {
    EXPECT_EQ(test_smem_single_allocation(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, MultipleAllocations) {
    EXPECT_EQ(test_smem_multiple_allocations(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, AllocationAlignment) {
    EXPECT_EQ(test_smem_allocation_alignment(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, TaskWrite) {
    EXPECT_EQ(test_smem_task_write(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, MultipleTaskWrites) {
    EXPECT_EQ(test_smem_multiple_task_writes(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, TaskOverflow) {
    EXPECT_EQ(test_smem_task_overflow(), TEST_SUCCESS);
}

TEST_F(SmemAllocatorTest, ConcurrentAllocations) {
    EXPECT_EQ(test_smem_concurrent_allocations(), TEST_SUCCESS);
}
