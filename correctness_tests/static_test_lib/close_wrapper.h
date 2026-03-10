#ifndef ANDES_CLOSE_WRAPPER_H
#define ANDES_CLOSE_WRAPPER_H

#include <cstdint>

extern "C" {
    // Basic close test - billion tasks
    void test_close_billion_tasks(int* result);
    
    // Close with multiple for_each loops
    void test_close_multiple_loops(int* result);
    
    // Close with subflow
    void test_close_with_subflow(int* result);
    
    // Close with while loop
    void test_close_with_while_loop(int* result);
    
    // Close with 50% filter
    void test_close_with_filter_50_percent(int* result);
    
    // Close with filter leaving only one thread
    void test_close_with_single_thread_filter(int* result);
    
    // Close with BlockSize=32
    void test_close_with_block_size_32(int* result);
}

#endif // ANDES_CLOSE_WRAPPER_H
