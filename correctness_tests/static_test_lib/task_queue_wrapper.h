#ifndef TASK_QUEUE_WRAPPER_H
#define TASK_QUEUE_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

int test_task_queue_bulk_enqueue_single_block();
int test_task_queue_bulk_enqueue_multiple_blocks();
int test_task_queue_bulk_enqueue_partial_block();
int test_task_queue_bulk_enqueue_concurrent();
int test_task_queue_bulk_parallel_single_block();
int test_task_queue_bulk_parallel_multiple_blocks();
int test_task_queue_bulk_parallel_large_batch();
int test_task_queue_bulk_parallel_multi_round(int offset);

int test_task_queue_no_mempool_single_block();
int test_task_queue_no_mempool_multiple_blocks();

#endif
