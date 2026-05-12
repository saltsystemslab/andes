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

// Benchmark entry point used by the standalone runner (no sanitizer).
// Inserts `n_keys` from a starting capacity of `initial_cap` and prints the
// elapsed wall time of the insert phase.  Returns TEST_SUCCESS iff the reduce
// count equals n_keys.  Allocates the gallatin pool and executor sized for
// `n_keys` (must be sized appropriately by the caller).
int test_dht_benchmark_inserts(uint64_t n_keys,
                               uint64_t initial_cap,
                               uint64_t pool_bytes,
                               uint32_t n_queues,
                               uint32_t tasks_per_queue,
                               uint64_t blocks_in_pool,
                               uint64_t slots_per_block);

#endif // DYNAMIC_HASH_TABLE_WRAPPER_H
