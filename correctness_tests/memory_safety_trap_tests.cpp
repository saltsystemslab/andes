// SPDX-License-Identifier: BSD-3-Clause
//
// Verifies that Andes's opt-in memory-safety modes actually ABORT on corruption
// (not just on the happy path). Each trap poisons the CUDA context / aborts the
// process, so it can't be tested in-process; instead the driver re-execs itself
// as a subprocess ("--run-trap=NAME"), which triggers exactly one corruption and
// reports whether the safety system's device trap fired. The driver process
// itself never touches CUDA, so there's no CUDA-across-fork hazard.
//
// These tests only do real work under -DANDES_POISON / -DANDES_TRACK_ALLOCS
// (e.g. the `dev-sanitizer` CMake preset); otherwise they skip.

#include <gtest/gtest.h>
#include "static_test_lib/memory_safety_trap_wrapper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <string>

static std::string g_self;  // absolute path to this binary, for re-exec

// Run this binary as a subprocess to trigger `name`; return its combined output.
// `timeout` bounds a hung child so a failure can't wedge the suite.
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

static void expect_trap(const char* name) {
    std::string out = run_trap_subprocess(name);
    EXPECT_NE(out.find("ANDES_TRAP_FIRED"), std::string::npos)
        << "expected the safety system to trap on '" << name << "'. Output:\n" << out;
    EXPECT_EQ(out.find("ANDES_TRAP_MISSED"), std::string::npos)
        << "corruption '" << name << "' went undetected. Output:\n" << out;
}

TEST(MemorySafetyTrapTest, PoisonOutOfBoundsTraps) {
    if (!memsafe_trap_poison_enabled()) GTEST_SKIP() << "ANDES_POISON not defined";
    expect_trap("oob");
}

TEST(MemorySafetyTrapTest, DoubleFreeTraps) {
    if (!memsafe_trap_track_enabled()) GTEST_SKIP() << "ANDES_TRACK_ALLOCS not defined";
    expect_trap("double-free");
}

TEST(MemorySafetyTrapTest, UnknownPointerFreeTraps) {
    if (!memsafe_trap_track_enabled()) GTEST_SKIP() << "ANDES_TRACK_ALLOCS not defined";
    expect_trap("unknown-free");
}

// Always-run GPU touch. The three trap tests above run their CUDA work in
// re-exec'd child processes (and all skip in the default build), so the DRIVER
// process itself makes zero CUDA calls. Under compute-sanitizer that exits
// non-zero ("Target application terminated before first instrumented API call")
// and run_tests.sh reads the whole suite as failed. One no-op kernel launch
// keeps the sanitizer gate green. Mirrors autotune_tests' AutotuneSanitizer.Touch.
TEST(MemorySafetyTrapSanitizer, Touch) {
    EXPECT_EQ(memsafe_sanitizer_touch(), 0);
}

int main(int argc, char** argv) {
    // Runner mode: trigger one trap and exit (invoked by run_trap_subprocess).
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--run-trap=", 11) == 0) {
            return memsafe_run_trap(argv[i] + 11);
        }
    }
    // Driver mode: record our own path for re-exec, then run the gtest suite.
    char abs[PATH_MAX];
    if (realpath(argv[0], abs)) g_self = abs; else g_self = argv[0];
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
