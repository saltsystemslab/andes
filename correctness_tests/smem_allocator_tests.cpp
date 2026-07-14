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

TEST_F(SmemAllocatorTest, ConcurrentAllocations) {
    EXPECT_EQ(test_smem_concurrent_allocations(), TEST_SUCCESS);
}

// Allocate across an indirect function-pointer call (mirrors the executor's
// run_direct barrier) — the scenario the offset-rederive allocator exists for.
TEST_F(SmemAllocatorTest, IndirectAllocation) {
    EXPECT_EQ(test_smem_indirect_allocation(), TEST_SUCCESS);
}
