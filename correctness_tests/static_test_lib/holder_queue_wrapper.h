#ifndef HOLDER_QUEUE_WRAPPER_H
#define HOLDER_QUEUE_WRAPPER_H

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

int test_holder_queue_enqueue_active();
int test_holder_queue_enqueue_passive();
int test_holder_queue_switch_queues();
int test_holder_queue_reset();

#endif
