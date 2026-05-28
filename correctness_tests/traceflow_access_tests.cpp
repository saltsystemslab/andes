#include <gtest/gtest.h>
#include "static_test_lib/traceflow_access_wrapper.h"

// Regression guard for the TraceFlowTypes::NextContext private-access
// bug fixed by commit 0d79d21. The wrapper TU exercises variant F from
// debug/cudatuple_static_assert_repro.cu — namespace-scope references
// to CudaTuple specialisations AFTER a function that instantiates
// flows using those same specialisations. If the access quirk recurs
// the wrapper stops compiling and this entire binary fails to build.
//
// The runtime body is a stub: every meaningful check runs at compile
// time. Keeping a gtest TEST() here just so the binary is registered
// with the rest of the suite and shows up in summaries.
TEST(TraceFlowAccess, WrapperCompiles) {
    EXPECT_EQ(test_traceflow_access_compiles(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
