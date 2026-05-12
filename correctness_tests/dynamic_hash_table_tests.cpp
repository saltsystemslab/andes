#include <gtest/gtest.h>
#include "static_test_lib/dynamic_hash_table_wrapper.h"

class DynamicHashTableTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Inserts 1M keys into a table that starts at 1024 slots, triggering ~10
// on-device resize cycles.  Verifies the reduce count equals N_KEYS.
TEST_F(DynamicHashTableTest, Insert1MFrom1024) {
    EXPECT_EQ(test_dht_insert_1m_from_1024(), TEST_SUCCESS);
}

// Full insert + query: inserts 1M keys then looks up every key via a second
// Andes flow and verifies each stored value is key*2+7.
TEST_F(DynamicHashTableTest, InsertAndQuery1M) {
    EXPECT_EQ(test_dht_insert_and_query_1m(), TEST_SUCCESS);
}
