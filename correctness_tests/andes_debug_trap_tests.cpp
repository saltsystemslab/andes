// SPDX-License-Identifier: BSD-3-Clause
//
// Verifies that Andes's ANDES_DEBUG safety checks actually FIRE on misuse (not
// just on the happy path). Each check aborts the process / poisons the CUDA
// context, so it can't be tested in-process; the driver re-execs itself as a
// subprocess ("--run-trap=NAME"), which triggers exactly one misuse and reports
// whether the check fired. The driver process itself makes no CUDA calls (except
// the Touch test), so there's no CUDA-across-fork hazard.
//
// These tests only do real work under -DANDES_DEBUG (which activates the checks);
// otherwise they skip. Mirrors memory_safety_trap_tests.cpp.

#include <gtest/gtest.h>
#include "static_test_lib/andes_debug_trap_wrapper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <string>

static std::string g_self;  // absolute path to this binary, for re-exec

static std::string run_trap_subprocess(const char* name) {
    std::string cmd = "timeout 120 '" + g_self + "' --run-trap=" + name + " 2>&1";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return std::string("POPEN_FAILED");
    std::string out;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
    pclose(p);
    return out;
}

static void expect_check_fires(const char* name) {
    std::string out = run_trap_subprocess(name);
    // ANDES_CHECK (device) and ANDES_HOST_CHECK (host) both print "[andes] check
    // failed"; a device trap additionally prints "ANDES_TRAP_FIRED".
    bool fired = out.find("[andes] check failed") != std::string::npos ||
                 out.find("ANDES_TRAP_FIRED") != std::string::npos;
    EXPECT_TRUE(fired)
        << "expected an ANDES_DEBUG check to fire on '" << name << "'. Output:\n" << out;
    EXPECT_EQ(out.find("ANDES_TRAP_MISSED"), std::string::npos)
        << "misuse '" << name << "' went undetected. Output:\n" << out;
}

TEST(AndesDebugTrapTest, ConfigSlotsPerBlockZero) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("config-slots-zero");
}

TEST(AndesDebugTrapTest, ConfigNQueuesZero) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("config-nqueues-zero");
}

TEST(AndesDebugTrapTest, ConfigPoolBlocksZero) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("config-pool-zero");
}

TEST(AndesDebugTrapTest, MaxThreadsPerTaskNonPow2) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("max-threads-nonpow2");
}

// Verifies tasks_per_queue is honored: an explicit pool too small to back the
// requested depth trips the invariant check in Builder::build().
TEST(AndesDebugTrapTest, TasksPerQueueOverflow) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("tasks-per-queue-overflow");
}

// Verifies a for_each that expands to 0 tasks without .may_be_empty() traps at
// runtime (device-side ANDES_CHECK in the FOR_EACH handler).
TEST(AndesDebugTrapTest, EmptyForEachNotMarked) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("empty-for-each");
}

// Verifies get_task_id() traps when read in a stage whose tid is not a fan-out
// coordinate (device-side ANDES_CHECK in TaskPathContext::get_task_id).
TEST(AndesDebugTrapTest, TidNotCoordinate) {
    if (!andes_debug_trap_enabled()) GTEST_SKIP() << "ANDES_DEBUG not defined";
    expect_check_fires("tid-not-coordinate");
}

// Always-run GPU touch (see memory_safety_trap_tests): keeps the sanitizer gate
// green on the otherwise CUDA-less driver process.
TEST(AndesDebugTrapSanitizer, Touch) {
    EXPECT_EQ(andes_debug_sanitizer_touch(), 0);
}

int main(int argc, char** argv) {
    // Runner mode: trigger one check and exit (invoked by run_trap_subprocess).
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--run-trap=", 11) == 0) {
            return andes_debug_run_trap(argv[i] + 11);
        }
    }
    // Driver mode: record our own path for re-exec, then run the gtest suite.
    char abs[PATH_MAX];
    if (realpath(argv[0], abs)) g_self = abs; else g_self = argv[0];
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
