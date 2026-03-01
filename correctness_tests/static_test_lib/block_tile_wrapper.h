#ifndef BLOCK_TILE_WRAPPER_H
#define BLOCK_TILE_WRAPPER_H

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

int test_block_size_4();
int test_block_size_16();
int test_block_size_256();
int test_fusion_same_block_size();
int test_block_team_sum();
int test_tile_team_max();

#endif // BLOCK_TILE_WRAPPER_H
