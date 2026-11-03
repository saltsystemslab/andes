#include <gtest/gtest.h>
#include "static_test_lib/runtime_wrapper.h"

// Each test owns its andes::runtime (no suite-level allocator init).
class RuntimeTests : public ::testing::Test {};

TEST_F(RuntimeTests, DefaultFlow) {
    int result = 0;
    test_runtime_default_flow(&result);
    EXPECT_EQ(result, 1) << "default andes::runtime + flow(rt) failed";
}

TEST_F(RuntimeTests, ExplicitBudget) {
    int result = 0;
    test_runtime_explicit_budget(&result);
    EXPECT_EQ(result, 1) << "executor + allocator must exactly fill the memory budget";
}

TEST_F(RuntimeTests, BudgetTooSmall) {
    int result = 0;
    test_runtime_budget_too_small(&result);
    EXPECT_EQ(result, 1) << "too-small budget must throw cleanly";
}

TEST_F(RuntimeTests, CustomAndExtraExecutor) {
    int result = 0;
    test_runtime_custom_and_extra_executor(&result);
    EXPECT_EQ(result, 1) << "basic_runtime<Exec256> / make_executor failed";
}

TEST_F(RuntimeTests, Sequential) {
    int result = 0;
    test_runtime_sequential(&result);
    EXPECT_EQ(result, 1) << "back-to-back runtimes failed";
}
