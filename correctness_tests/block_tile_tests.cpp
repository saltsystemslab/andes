#include <gtest/gtest.h>
#include "static_test_lib/block_tile_wrapper.h"

class BlockTileTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(BlockTileTest, BlockSize4) {
    EXPECT_EQ(test_block_size_4(), TEST_SUCCESS);
}

TEST_F(BlockTileTest, BlockSize16) {
    EXPECT_EQ(test_block_size_16(), TEST_SUCCESS);
}

TEST_F(BlockTileTest, BlockSize256) {
    EXPECT_EQ(test_block_size_256(), TEST_SUCCESS);
}

TEST_F(BlockTileTest, FusionSameBlockSize) {
    EXPECT_EQ(test_fusion_same_block_size(), TEST_SUCCESS);
}

TEST_F(BlockTileTest, BlockTeamSum) {
    EXPECT_EQ(test_block_team_sum(), TEST_SUCCESS);
}

TEST_F(BlockTileTest, TileTeamMax) {
    EXPECT_EQ(test_tile_team_max(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
