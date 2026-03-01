#ifndef MULTI_QUEUE_WRAPPER_H
#define MULTI_QUEUE_WRAPPER_H

#ifdef __cplusplus
extern "C" {
#endif

// Test result codes
#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Test task structure for C interface
struct TestTask {
    int id;
    float value;
};

// Basic functionality tests
int test_multi_queue_creation();
int test_multi_queue_enqueue_single();
int test_multi_queue_enqueue_multiple();
int test_multi_queue_read_task();
int test_multi_queue_thread_counts();
int test_multi_queue_large_scale();
int test_multi_queue_concurrent_access();
int test_multi_queue_minimal_config();
int test_multi_queue_memory_pool_sharing();

// Queue selection tests
int test_queue_selection_routing();

// Stress tests
int test_multi_queue_stress_500k();
int test_multi_queue_memory_recycling();

// Bulk enqueue tests
int test_task_queue_bulk_enqueue_single_block();
int test_task_queue_bulk_enqueue_multiple_blocks();
int test_task_queue_bulk_enqueue_partial_block();
int test_task_queue_bulk_enqueue_concurrent();

#ifdef __cplusplus
}
#endif

#endif // MULTI_QUEUE_WRAPPER_H
