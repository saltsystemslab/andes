#ifndef DYNAMIC_HASH_TABLE_WRAPPER_H
#define DYNAMIC_HASH_TABLE_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Insert 1M unique keys (key_i = i, value_i = i*2+7) into a table that starts
// at 1024 slots, triggering ~10 on-device resize cycles.
// Verifies all N keys are inserted exactly once via reduce count.
int test_dht_insert_1m_from_1024();

// Same insert as above, then queries every inserted key and verifies the stored
// value matches the expected value_i = i*2+7.
// Verifies found_count == N via a second flow.
int test_dht_insert_and_query_1m();

#endif // DYNAMIC_HASH_TABLE_WRAPPER_H
