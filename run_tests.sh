#!/bin/bash

# Script to build and run all tests with optional compute-sanitizer
# Usage: ./run_tests.sh [--sanitizer] [build_dir]

set -e

# Parse arguments
USE_SANITIZER=false
CUSTOM_BUILD_DIR=""
for arg in "$@"; do
    if [[ "$arg" == "--sanitizer" ]]; then
        USE_SANITIZER=true
    else
        CUSTOM_BUILD_DIR="$arg"
    fi
done

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
if [ -n "$CUSTOM_BUILD_DIR" ]; then
    BUILD_DIR="$CUSTOM_BUILD_DIR"
else
    BUILD_DIR="${SCRIPT_DIR}/build"
fi
# Strip trailing slash so RESULTS_FILE doesn't end up with "build//file.txt",
# which some `tee` implementations refuse to open.
BUILD_DIR="${BUILD_DIR%/}"
mkdir -p "$BUILD_DIR"
# Make BUILD_DIR absolute. RESULTS_FILE is derived from it and every `tee` runs
# AFTER the `cd "$BUILD_DIR"` below; a relative BUILD_DIR (e.g. `run_tests.sh
# --sanitizer build`) would then resolve RESULTS_FILE against the new CWD
# ("build/build/…"), so tee fails and the script aborts before any test runs.
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"
RESULTS_FILE="${BUILD_DIR}/test_results_$(date +%Y%m%d_%H%M%S).txt"

echo "========================================" | tee "$RESULTS_FILE"
echo "Andes Test Suite" | tee -a "$RESULTS_FILE"
echo "$(date)" | tee -a "$RESULTS_FILE"
if [ "$USE_SANITIZER" = true ]; then
    echo "Running with compute-sanitizer" | tee -a "$RESULTS_FILE"
else
    echo "Running without sanitizer" | tee -a "$RESULTS_FILE"
fi
echo "========================================" | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

# Create build directory
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Build all tests
echo -e "${YELLOW}Building tests...${NC}"
# cmake .. > /dev/null 2>&1

# Build only the test targets
TEST_TARGETS=(
    "flow_chain_tests"
    "multi_queue_tests"
    "task_executor_tests"
    "task_queue_tests"
    "for_each_tests"
    "holder_queue_tests"
    "metadata_injection_tests"
    "smem_allocator_tests"
    "block_tile_tests"
    "concurrent_vector_tests"
    "aggregate_tests"
    "subflow_tests"
    "autotune_tests"
    "while_loop_tests"
    "wave_in_while_loop_tests"
    "multi_wave_tests"
    "reducer_tests"
    "lambda_reducer_tests"
    "deterministic_reduce_tests"
    "close_tests"
    "runtime_tests"
    "load_tests"
    "local_vector_tests"
    "carry_readd_tests"
    "aggregate_by_key_tests"
    "composition_matrix_tests"
    "ctx_allocate_tests"
    "with_timer_tests"
    "recurse_tests"
    "device_flow_tests"
    "frontier_tests"
    "frontier_overflow_tests"
    "frontier_warn_off_tests"
    "flow_control_tests"
    "dynamic_hash_table_tests"
    "singleton_multi_tu_tests"
    "memory_safety_tests"
    "memory_safety_trap_tests"
    "inline_optimization_tests"
    "traceflow_access_tests"
    "lambda_diagnostics_tests"
    "lambda_coverage_tests"
    "monad_flow_tests"
    # Suites registered in correctness_tests/CMakeLists.txt that were previously
    # built by CI but never executed by this runner (they were absent from this
    # list). These cover headline features — determinism and the typed-reduce
    # fast path — so they belong in the gate. Perf-only suites
    # (deterministic_*_perf_tests) are intentionally excluded: they measure
    # timing, not correctness.
    "deterministic_aggregate_tests"
    "deterministic_reduce_stability_tests"
    "typed_kernel_chain_tests"
    "scan_sort_tests"
    "sort_ext_tests"
    "agg_phase3_unit_tests"
    "agg_tree_node_unit_tests"
    # New coverage added in this pass.
    "saturate_tests"
    "fusion_runtime_tests"
)

# Build all test targets in parallel via umbrella target
echo "Building all test targets in parallel..." | tee -a "$RESULTS_FILE"
# NB: check cmake's exit via PIPESTATUS[0], not the pipeline's — piping into tee
# makes the pipeline exit tee's status (always 0), which silently masked build
# failures (a broken build then only surfaced as "MISSING binary" per-suite, or
# rc=0 if the failed target wasn't in TEST_TARGETS).
cmake --build . --parallel "$(nproc)" --target all_tests 2>&1 | tee -a "$RESULTS_FILE"
BUILD_RC=${PIPESTATUS[0]}
if [ "$BUILD_RC" -ne 0 ]; then
    echo -e "${RED}Build failed (cmake exit $BUILD_RC)! Fix the build before running tests.${NC}" | tee -a "$RESULTS_FILE"
    exit 1
fi

echo -e "${GREEN}All tests built successfully${NC}" | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

# List of test executables (same as build targets)
TESTS=("${TEST_TARGETS[@]}")

# Run each test
PASSED=0
FAILED=0
TOTAL=0
FAILED_TESTS=()
TOTAL_SANITIZER_ERRORS=0
TOTAL_TEST_METHODS=0
PASSED_TEST_METHODS=0
FAILED_TEST_METHODS=0
SKIPPED_TEST_METHODS=0

for test in "${TESTS[@]}"; do
    if [ -f "correctness_tests/$test" ]; then
        TOTAL=$((TOTAL + 1))
        echo "========================================" | tee -a "$RESULTS_FILE"
        echo "Running: $test" | tee -a "$RESULTS_FILE"
        echo "========================================" | tee -a "$RESULTS_FILE"
        
        TEST_OUTPUT=$(mktemp)

        # Per-suite environment. The autotune JIT end-to-end cases (AutotuneE2E.
        # BasicSweep/FullSweep/LinearSweep) self-skip unless ANDES_AUTOTUNE_E2E=1
        # because each variant spawns nvcc + dlopen (multi-second). Enable them
        # in the non-sanitizer gate so the full/linear sweep paths are actually
        # exercised; leave them skipped under compute-sanitizer (running nvcc
        # under memcheck is slow and isn't what that pass validates). Building
        # the suite already requires nvcc, so it is on PATH here.
        TEST_ENV=()
        if [ "$test" = "autotune_tests" ] && [ "$USE_SANITIZER" = false ]; then
            TEST_ENV=(ANDES_AUTOTUNE_E2E=1)
        fi

        if [ "$USE_SANITIZER" = true ]; then
            # Run with compute-sanitizer. Use PIPESTATUS[0] — evaluating the
            # `if` on the pipeline checks tee's exit (always 0), not the
            # test binary's exit.
            #
            # ANDES_SANITIZER=1 lets long-running tests (e.g. Bug11
            # legacy reducer stress) scale their iteration count down
            # so the sanitizer pass doesn't run for hours.
            ANDES_SANITIZER=1 compute-sanitizer --tool memcheck "./correctness_tests/$test" 2>&1 | tee "$TEST_OUTPUT" | tee -a "$RESULTS_FILE"
            BINARY_EXIT=${PIPESTATUS[0]}

            # Count sanitizer errors
            SANITIZER_ERRORS=$(grep -c "========= ERROR SUMMARY:" "$TEST_OUTPUT" 2>/dev/null || echo "0")
            SANITIZER_ERRORS=$(echo "$SANITIZER_ERRORS" | tr -d '[:space:]')
            if [ "$SANITIZER_ERRORS" -gt 0 ]; then
                ERROR_COUNT=$(grep "========= ERROR SUMMARY:" "$TEST_OUTPUT" | grep -oP '\d+(?= error)' 2>/dev/null || echo "0")
                ERROR_COUNT=$(echo "$ERROR_COUNT" | tr -d '[:space:]')
                TOTAL_SANITIZER_ERRORS=$((TOTAL_SANITIZER_ERRORS + ERROR_COUNT))
                echo "  Sanitizer errors: $ERROR_COUNT" | tee -a "$RESULTS_FILE"
            fi
        else
            # Run without sanitizer (TEST_ENV is empty for every suite except
            # autotune_tests — see the per-suite environment note above).
            env "${TEST_ENV[@]}" "./correctness_tests/$test" 2>&1 | tee "$TEST_OUTPUT" | tee -a "$RESULTS_FILE"
            BINARY_EXIT=${PIPESTATUS[0]}
        fi

        # Count test outcomes — include SKIPPED so the total reflects what GTest ran.
        # Use || true (not || echo "0") because grep -c always prints the count
        # (including "0") and exits 1 on zero matches; || echo "0" would
        # concatenate a second "0" producing "00".
        # Match only per-test result lines (they include timing "(N ms)").
        # The GTest summary block reuses [  FAILED  ] / [  SKIPPED ] without
        # timing, so filtering on "([0-9]* ms)" avoids double-counting.
        FAILED_COUNT=$(grep -cP "\[  FAILED  \].*\(\d+ ms\)" "$TEST_OUTPUT" 2>/dev/null || true)
        PASSED_COUNT=$(grep -cP "\[       OK \].*\(\d+ ms\)" "$TEST_OUTPUT" 2>/dev/null || true)
        SKIPPED_COUNT=$(grep -cP "\[  SKIPPED \].*\(\d+ ms\)" "$TEST_OUTPUT" 2>/dev/null || true)
        FAILED_COUNT="${FAILED_COUNT:-0}"; FAILED_COUNT=$(echo "$FAILED_COUNT" | tr -d '[:space:]')
        PASSED_COUNT="${PASSED_COUNT:-0}"; PASSED_COUNT=$(echo "$PASSED_COUNT" | tr -d '[:space:]')
        SKIPPED_COUNT="${SKIPPED_COUNT:-0}"; SKIPPED_COUNT=$(echo "$SKIPPED_COUNT" | tr -d '[:space:]')
        TEST_COUNT=$((FAILED_COUNT + PASSED_COUNT + SKIPPED_COUNT))

        # Accumulate totals
        TOTAL_TEST_METHODS=$((TOTAL_TEST_METHODS + TEST_COUNT))
        PASSED_TEST_METHODS=$((PASSED_TEST_METHODS + PASSED_COUNT))
        FAILED_TEST_METHODS=$((FAILED_TEST_METHODS + FAILED_COUNT))
        SKIPPED_TEST_METHODS=$((SKIPPED_TEST_METHODS + SKIPPED_COUNT))

        # A suite fails if the binary exited non-zero OR any GTest method failed.
        # Checking both catches: (a) crashes before GTest output, (b) GTest
        # failures where compute-sanitizer swallows the exit code.
        if [ "$BINARY_EXIT" -ne 0 ] || [ "$FAILED_COUNT" -gt 0 ]; then
            TEST_PASSED=false
        else
            TEST_PASSED=true
        fi

        if [ "$TEST_PASSED" = true ]; then
            echo -e "${GREEN}✓ $test PASSED${NC} ($PASSED_COUNT passed, $SKIPPED_COUNT skipped)" | tee -a "$RESULTS_FILE"
            PASSED=$((PASSED + 1))
        else
            echo -e "${RED}✗ $test FAILED${NC} ($FAILED_COUNT failed, $PASSED_COUNT passed, $SKIPPED_COUNT skipped)" | tee -a "$RESULTS_FILE"
            FAILED=$((FAILED + 1))
            FAILED_TESTS+=("$test")

            if [ "$TEST_COUNT" -eq 0 ] && [ "$BINARY_EXIT" -ne 0 ]; then
                echo "  (binary crashed before producing any GTest output)" | tee -a "$RESULTS_FILE"
            else
                echo "  Failed tests:" | tee -a "$RESULTS_FILE"
                grep "\[  FAILED  \]" "$TEST_OUTPUT" | sed 's/^/    /' | tee -a "$RESULTS_FILE"
            fi
        fi
        
        rm -f "$TEST_OUTPUT"
        echo "" | tee -a "$RESULTS_FILE"
    else
        # A suite listed in TEST_TARGETS with no binary means the build never
        # produced it — e.g. it was omitted from the all_tests dependency list.
        # Treat that as a hard failure: silently skipping a missing binary is
        # exactly how untested suites hid before (determinism, typed-reduce).
        echo -e "${RED}✗ $test MISSING — binary not built (is it in the all_tests deps?)${NC}" | tee -a "$RESULTS_FILE"
        TOTAL=$((TOTAL + 1))
        FAILED=$((FAILED + 1))
        FAILED_TESTS+=("$test (missing binary — not built)")
    fi
done

# Compile-time contract tests (static_asserts that must fire). Compile-only, so
# they are skipped under compute-sanitizer.
if [ "$USE_SANITIZER" != true ]; then
    echo "========================================" | tee -a "$RESULTS_FILE"
    echo "Running compile-time contract tests (ctest -L compile_fail)" | tee -a "$RESULTS_FILE"
    TOTAL=$((TOTAL + 1))
    if ctest -L compile_fail --output-on-failure 2>&1 | tee -a "$RESULTS_FILE"; [ "${PIPESTATUS[0]}" -eq 0 ]; then
        PASSED=$((PASSED + 1))
    else
        FAILED=$((FAILED + 1))
        FAILED_TESTS+=("compile_fail (ctest -L compile_fail)")
    fi
fi

# Summary
echo "========================================" | tee -a "$RESULTS_FILE"
echo "Test Summary" | tee -a "$RESULTS_FILE"
echo "========================================" | tee -a "$RESULTS_FILE"
echo "Test Suites:" | tee -a "$RESULTS_FILE"
echo "  Total:  $TOTAL" | tee -a "$RESULTS_FILE"
echo -e "  ${GREEN}Passed: $PASSED${NC}" | tee -a "$RESULTS_FILE"
if [ $FAILED -gt 0 ]; then
    echo -e "  ${RED}Failed: $FAILED${NC}" | tee -a "$RESULTS_FILE"
else
    echo "  Failed: $FAILED" | tee -a "$RESULTS_FILE"
fi
echo "" | tee -a "$RESULTS_FILE"
echo "Test Methods:" | tee -a "$RESULTS_FILE"
echo "  Total:  $TOTAL_TEST_METHODS" | tee -a "$RESULTS_FILE"
echo -e "  ${GREEN}Passed: $PASSED_TEST_METHODS${NC}" | tee -a "$RESULTS_FILE"
if [ $FAILED_TEST_METHODS -gt 0 ]; then
    echo -e "  ${RED}Failed: $FAILED_TEST_METHODS${NC}" | tee -a "$RESULTS_FILE"
else
    echo "  Failed: $FAILED_TEST_METHODS" | tee -a "$RESULTS_FILE"
fi
if [ $SKIPPED_TEST_METHODS -gt 0 ]; then
    echo "  Skipped: $SKIPPED_TEST_METHODS" | tee -a "$RESULTS_FILE"
fi

if [ $FAILED -gt 0 ]; then
    echo "" | tee -a "$RESULTS_FILE"
    echo "Failed test suites:" | tee -a "$RESULTS_FILE"
    for failed_test in "${FAILED_TESTS[@]}"; do
        echo "  - $failed_test" | tee -a "$RESULTS_FILE"
    done
fi

if [ "$USE_SANITIZER" = true ] && [ $TOTAL_SANITIZER_ERRORS -gt 0 ]; then
    echo "" | tee -a "$RESULTS_FILE"
    echo -e "${RED}Total compute-sanitizer errors: $TOTAL_SANITIZER_ERRORS${NC}" | tee -a "$RESULTS_FILE"
fi

echo "" | tee -a "$RESULTS_FILE"
echo "Results saved to: $RESULTS_FILE" | tee -a "$RESULTS_FILE"

# Exit with failure if any tests failed
if [ $FAILED -gt 0 ]; then
    exit 1
fi

exit 0
