#ifndef LAMBDA_DIAGNOSTICS_WRAPPER_H
#define LAMBDA_DIAGNOSTICS_WRAPPER_H

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Compiles iff all the SFINAE / NVCC-builtin trait probes return the
// expected booleans. Running the function just returns TEST_SUCCESS;
// the value of the test is the static_asserts that fire at compile time.
int test_lambda_diagnostics_traits();

// Builds and executes a flow whose every operator takes a lambda. Returns
// TEST_SUCCESS iff the result matches the expected value (verifies the
// new diagnostics did not regress the happy path).
int test_lambda_diagnostics_happy_path();

#endif // LAMBDA_DIAGNOSTICS_WRAPPER_H
