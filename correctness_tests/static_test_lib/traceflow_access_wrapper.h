#ifndef TRACEFLOW_ACCESS_WRAPPER_H
#define TRACEFLOW_ACCESS_WRAPPER_H

// Compile-time regression test for the TraceFlowTypes private-access
// quirk (see traceflow_access_wrapper.cu for details). The whole value
// of the test is that the wrapper TU compiles — the runtime function
// below is a stub that always succeeds.

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

int test_traceflow_access_compiles();

#endif // TRACEFLOW_ACCESS_WRAPPER_H
