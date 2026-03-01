#include <gtest/gtest.h>
#include "metadata_builder_wrapper.h"

TEST(MetadataSegmentTest, SingleReduce) {
    EXPECT_EQ(test_segment_single_reduce(), 1);
}

TEST(MetadataSegmentTest, DoubleReduce) {
    EXPECT_EQ(test_segment_double_reduce(), 1);
}

TEST(MetadataSegmentTest, NoReduce) {
    EXPECT_EQ(test_segment_no_reduce(), 1);
}

TEST(MetadataSegmentTest, AddMetadataSingle) {
    EXPECT_EQ(test_segment_add_metadata(), 1);
}

TEST(MetadataSegmentTest, AddMetadataDouble) {
    EXPECT_EQ(test_segment_add_metadata_double(), 1);
}

TEST(MetadataSegmentTest, NoMetadataAdded) {
    EXPECT_EQ(test_segment_no_metadata_added(), 1);
}

TEST(MetadataSegmentTest, FullPipeline) {
    EXPECT_EQ(test_full_pipeline(), 1);
}

TEST(MetadataSegmentTest, ExecuteWithMetadata) {
    EXPECT_EQ(test_execute_with_metadata(), 1);
}

TEST(MetadataSegmentTest, DebugInjection) {
    EXPECT_EQ(test_debug_injection(), 1);
}
