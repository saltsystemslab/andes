#include <gtest/gtest.h>
#include <cstdlib>
#include <cstring>
#include "static_test_lib/autotune_wrapper.h"

// ─── Unit tests (always run) ─────────────────────────────────────────────
// Hermetic checks on andes::autotune_detail: variant generation, holder
// introspection, cache I/O, fingerprint stability. No nvcc invoked.
TEST(AutotuneUnit, EnumeratePow2Basic) {
    EXPECT_EQ(test_autotune_enumerate_pow2_basic(), TEST_SUCCESS);
}
TEST(AutotuneUnit, EnumeratePow2Misaligned) {
    EXPECT_EQ(test_autotune_enumerate_pow2_misaligned(), TEST_SUCCESS);
}
TEST(AutotuneUnit, EnumeratePow2Single) {
    EXPECT_EQ(test_autotune_enumerate_pow2_single(), TEST_SUCCESS);
}
TEST(AutotuneUnit, CartesianProductEmpty) {
    EXPECT_EQ(test_autotune_cartesian_product_empty(), TEST_SUCCESS);
}
TEST(AutotuneUnit, CartesianProductSingleDim) {
    EXPECT_EQ(test_autotune_cartesian_product_single_dim(), TEST_SUCCESS);
}
TEST(AutotuneUnit, CartesianProductTwoDimsLexOrder) {
    EXPECT_EQ(test_autotune_cartesian_product_two_dims_lex_order(), TEST_SUCCESS);
}
TEST(AutotuneUnit, DescribeFlowOneBlockRange) {
    EXPECT_EQ(test_autotune_describe_flow_one_block_range(), TEST_SUCCESS);
}
TEST(AutotuneUnit, DescribeFlowSubflowRecursive) {
    EXPECT_EQ(test_autotune_describe_flow_subflow_recursive(), TEST_SUCCESS);
}
TEST(AutotuneUnit, LinkTiedHolders) {
    EXPECT_EQ(test_autotune_link_tied_holders(), TEST_SUCCESS);
}
TEST(AutotuneUnit, LinkTiedOrphanFails) {
    EXPECT_EQ(test_autotune_link_tied_orphan_fails(), TEST_SUCCESS);
}
TEST(AutotuneUnit, CollectTunableExcludesTied) {
    EXPECT_EQ(test_autotune_collect_tunable_excludes_tied(), TEST_SUCCESS);
}
TEST(AutotuneUnit, WinnerCacheRoundtrip) {
    EXPECT_EQ(test_autotune_winner_cache_roundtrip(), TEST_SUCCESS);
}
TEST(AutotuneUnit, WinnersValidFor) {
    EXPECT_EQ(test_autotune_winners_valid_for(), TEST_SUCCESS);
}
TEST(AutotuneUnit, FingerprintStability) {
    EXPECT_EQ(test_autotune_fingerprint_stability(), TEST_SUCCESS);
}
TEST(AutotuneUnit, FingerprintDistinguishesBounds) {
    EXPECT_EQ(test_autotune_fingerprint_distinguishes_bounds(), TEST_SUCCESS);
}

// ─── End-to-end smoke test (opt-in) ──────────────────────────────────────
// Actual `.submit_autotune()` sweep against a tiny flow. Each variant pays
// the nvcc compile cost, so this is multi-second per run. Gated on the env
// var ANDES_AUTOTUNE_E2E=1 so the default suite stays fast; CI / local
// validation runs export the var before invoking the binary.
TEST(AutotuneE2E, BasicSweep) {
    const char* gate = std::getenv("ANDES_AUTOTUNE_E2E");
    if (!gate || std::strcmp(gate, "1") != 0) {
        GTEST_SKIP() << "ANDES_AUTOTUNE_E2E not set; skipping JIT smoke test "
                        "(set ANDES_AUTOTUNE_E2E=1 to enable — runs nvcc + dlopen).";
    }
#ifndef ANDES_AUTOTUNE
    GTEST_SKIP() << "Built with -DANDES_AUTOTUNE=OFF — no JIT machinery to test.";
#else
    EXPECT_EQ(test_autotune_e2e_basic_sweep(), TEST_SUCCESS);
#endif
}

// Full cartesian sweep over two tunable axes; tuned result must match the
// untuned closed form. Same gating/cost profile as BasicSweep.
TEST(AutotuneE2E, FullSweep) {
    const char* gate = std::getenv("ANDES_AUTOTUNE_E2E");
    if (!gate || std::strcmp(gate, "1") != 0) {
        GTEST_SKIP() << "ANDES_AUTOTUNE_E2E not set; skipping JIT sweep.";
    }
#ifndef ANDES_AUTOTUNE
    GTEST_SKIP() << "Built with -DANDES_AUTOTUNE=OFF — no JIT machinery to test.";
#else
    EXPECT_EQ(test_autotune_e2e_full_sweep(), TEST_SUCCESS);
#endif
}

// Linear (per-axis) sweep over the same two axes; must reach the same result.
TEST(AutotuneE2E, LinearSweep) {
    const char* gate = std::getenv("ANDES_AUTOTUNE_E2E");
    if (!gate || std::strcmp(gate, "1") != 0) {
        GTEST_SKIP() << "ANDES_AUTOTUNE_E2E not set; skipping JIT sweep.";
    }
#ifndef ANDES_AUTOTUNE
    GTEST_SKIP() << "Built with -DANDES_AUTOTUNE=OFF — no JIT machinery to test.";
#else
    EXPECT_EQ(test_autotune_e2e_linear_sweep(), TEST_SUCCESS);
#endif
}

// ─── Always-run GPU touch ────────────────────────────────────────────────
// The unit tests are pure host logic and AutotuneE2E.BasicSweep skips by
// default, so without this the binary makes zero CUDA calls — under
// compute-sanitizer that exits non-zero ("Target application terminated before
// first instrumented API call") and run_tests.sh reads it as a failure. This
// launches a no-op kernel so there's always one instrumented CUDA call.
TEST(AutotuneSanitizer, Touch) {
    EXPECT_EQ(test_autotune_sanitizer_touch(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
