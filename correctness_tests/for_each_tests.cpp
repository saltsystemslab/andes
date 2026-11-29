#include <gtest/gtest.h>
#include "static_test_lib/for_each_wrapper.h"

class ForEachTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(ForEachTest, DimsGetSize2x2) {
    EXPECT_EQ(test_dims_get_size_2x2(), TEST_SUCCESS);
}

TEST_F(ForEachTest, DimsGetDimsFromTid2x2) {
    EXPECT_EQ(test_dims_get_dims_from_tid_2x2(), TEST_SUCCESS);
}

TEST_F(ForEachTest, DimsGetSize3x4x5) {
    EXPECT_EQ(test_dims_get_size_3x4x5(), TEST_SUCCESS);
}

TEST_F(ForEachTest, DimsGetDimsFromTid3x4x5) {
    EXPECT_EQ(test_dims_get_dims_from_tid_3x4x5(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachMetadataCreation) {
    EXPECT_EQ(test_foreach_metadata_creation(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachMetadataGetCoords) {
    EXPECT_EQ(test_foreach_metadata_get_coords(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachBasicFlow) {
    EXPECT_EQ(test_foreach_basic_flow(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachWithTransform) {
    EXPECT_EQ(test_foreach_with_transform(), TEST_SUCCESS);
}


TEST_F(ForEachTest, ForEachWithReduce) {
    EXPECT_EQ(test_foreach_with_reduce(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachWithReduceU64) {
    EXPECT_EQ(test_foreach_with_reduce_u64(), TEST_SUCCESS);
}


TEST_F(ForEachTest, ForEachWithFilterAndReduce) {
    EXPECT_EQ(test_foreach_with_filter_and_reduce(), TEST_SUCCESS);
}


TEST_F(ForEachTest, ForEachNestedMillion) {
    EXPECT_EQ(test_foreach_nested_million(), TEST_SUCCESS);
}


TEST_F(ForEachTest, ForEachNestedBillion) {
    EXPECT_EQ(test_foreach_nested_billion(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachBillionBlock4) {
    EXPECT_EQ(test_foreach_billion_block4(), TEST_SUCCESS);
}


TEST_F(ForEachTest, ForEachDynamicFanout) {
    EXPECT_EQ(test_foreach_dynamic_fanout(), TEST_SUCCESS);
}


TEST_F(ForEachTest, ForEachSmallFanout) {
    EXPECT_EQ(test_foreach_small_fanout(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachMillionFanout) {
    EXPECT_EQ(test_foreach_million_fanout(), TEST_SUCCESS);
}

TEST_F(ForEachTest, ForEachZeroDimsNoClose) {
    EXPECT_EQ(test_foreach_zero_dims_no_close(), TEST_SUCCESS);
}

TEST_F(ForEachTest, Coords2DTypedReduce) {
    EXPECT_EQ(test_foreach_2d_coords_typed_reduce(), TEST_SUCCESS);
}

TEST_F(ForEachTest, Coords3DTypedReduce) {
    EXPECT_EQ(test_foreach_3d_coords_typed_reduce(), TEST_SUCCESS);
}

TEST_F(ForEachTest, Coords2DInSubflow) {
    EXPECT_EQ(test_foreach_2d_coords_in_subflow(), TEST_SUCCESS);
}

TEST_F(ForEachTest, NoFuseRuntime) {
    EXPECT_EQ(test_foreach_no_fuse_runtime(), TEST_SUCCESS);
}

TEST_F(ForEachTest, PartitionBy) {
    EXPECT_EQ(test_foreach_partition_by(), TEST_SUCCESS);
}

TEST_F(ForEachTest, Coords2DSort) {
    EXPECT_EQ(test_coords_2d_sort(), TEST_SUCCESS);
}

TEST_F(ForEachTest, Coords3DScan) {
    EXPECT_EQ(test_coords_3d_scan(), TEST_SUCCESS);
}

TEST_F(ForEachTest, Coords2DReduceByKey) {
    EXPECT_EQ(test_coords_2d_reduce_by_key(), TEST_SUCCESS);
}
