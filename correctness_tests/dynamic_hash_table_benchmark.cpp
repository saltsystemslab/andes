// Standalone benchmark for DynamicHashTable inserts (no GTest, no sanitizer).
// Usage: dynamic_hash_table_benchmark [n_keys] [initial_cap]
//   n_keys      default 100000000 (100M)
//   initial_cap default 1024
//
// With no args, runs a progressive sweep (1M → 10M → 100M) so that smaller
// sizes complete and report timings even if the largest configuration runs
// out of executor queue slots or pool memory.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "static_test_lib/dynamic_hash_table_wrapper.h"

// Pool is sized once, up-front, for the LARGEST workload in this process.
// reset_dht_allocator() in the wrapper no-ops after the first init.
static constexpr uint64_t MAX_POOL_BYTES = 32ULL * 1024ULL * 1024ULL * 1024ULL;

static int run_one(uint64_t n_keys, uint64_t initial_cap) {
    // Executor sized for n_keys (queues recycle, but the for_each spawns N
    // tasks at the leaves so peak in-flight ≈ N).
    uint32_t n_queues;
    uint32_t tasks_per_queue;
    uint64_t blocks_in_pool;
    uint64_t slots_per_block;
    if (n_keys <= 2'000'000ULL) {
        n_queues        = 64;
        tasks_per_queue = 100'000;
        blocks_in_pool  = 10'000;
        slots_per_block = 1024;
    } else if (n_keys <= 20'000'000ULL) {
        n_queues        = 128;
        tasks_per_queue = 200'000;
        blocks_in_pool  = 30'000;
        slots_per_block = 1024;
    } else {
        // 100M-class: huge executor pool to hold the leaf-task wave +
        // any waiters that pile up during the largest resize.
        n_queues        = 64;
        tasks_per_queue = 4'000'000;     // 64 × 4M = 256M queue slots
        blocks_in_pool  = 300'000;
        slots_per_block = 1024;          // 300M Task object slots
    }
    uint64_t pool_bytes = MAX_POOL_BYTES;  // first call sizes; later calls no-op

    printf(">>> benchmark n_keys=%llu initial_cap=%llu  "
           "pool=%lluGB  queues=%u×%u  pool_blocks=%llu×%llu\n",
           (unsigned long long)n_keys, (unsigned long long)initial_cap,
           (unsigned long long)(pool_bytes >> 30),
           n_queues, tasks_per_queue,
           (unsigned long long)blocks_in_pool,
           (unsigned long long)slots_per_block);

    int rc = test_dht_benchmark_inserts(n_keys, initial_cap,
                                        pool_bytes,
                                        n_queues, tasks_per_queue,
                                        blocks_in_pool, slots_per_block);
    if (rc != TEST_SUCCESS) {
        printf("    BENCHMARK FAILED at n_keys=%llu (insert count mismatch)\n",
               (unsigned long long)n_keys);
    }
    return rc;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);  // unbuffered so we see progress
    setvbuf(stderr, nullptr, _IONBF, 0);

    uint64_t n_keys      = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 1'000'000ULL;
    uint64_t initial_cap = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1024ULL;
    return run_one(n_keys, initial_cap) == TEST_SUCCESS ? 0 : 1;
}
