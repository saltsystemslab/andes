#include <gtest/gtest.h>
#include "static_test_lib/lambda_diagnostics_wrapper.h"

// Validates the SFINAE / NVCC-builtin trait probes that back the
// call-site host-lambda diagnostic and the deferred signature
// diagnostic. If the trait predicates regress, the wrapper TU fails to
// compile — running this test is the "yes, the static_asserts inside
// compiled successfully" signal.
TEST(LambdaDiagnostics, TraitProbes) {
    EXPECT_EQ(test_lambda_diagnostics_traits(), TEST_SUCCESS);
}

// Builds a full flow using lambdas at every operator point and runs it
// on-device. Guards against the new diagnostics regressing the happy
// path (e.g., a SFINAE check that accidentally rejects valid lambdas).
TEST(LambdaDiagnostics, HappyPathFlow) {
    EXPECT_EQ(test_lambda_diagnostics_happy_path(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
