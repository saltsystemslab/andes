#ifndef ANDES_RUNTIME_WRAPPER_H
#define ANDES_RUNTIME_WRAPPER_H

#include <cstdint>

extern "C" {
    // andes::runtime with defaults runs a for_each -> reduce flow; flow(rt) form.
    void test_runtime_default_flow(int* result);
    // Explicit budget: executor + allocator == budget, executor footprint > 0.
    void test_runtime_explicit_budget(int* result);
    // A budget smaller than executor + allocator minimum throws and leaves no allocator behind.
    void test_runtime_budget_too_small(int* result);
    // basic_runtime with a non-default executor type + config, plus make_executor().
    void test_runtime_custom_and_extra_executor(int* result);
    // Two runtimes back to back (teardown fully releases; the second re-initializes).
    void test_runtime_sequential(int* result);
}

#endif
