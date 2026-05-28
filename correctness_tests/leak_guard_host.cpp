/**
 * @file leak_guard_host.cpp
 * @brief Host-side (gtest) half of the leak guard. See leak_guard.h.
 *
 * Defines the TestEventListener and install function. Calls into
 * leak_guard.cu's plain-C++ wrappers for the actual snapshot/diff.
 */

#include "leak_guard.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>     // getenv
#include <cstring>
#include <gtest/gtest.h>

namespace andes {

namespace {

struct LeakGuardState {
    uint64_t snap_seq = 0;
    uint64_t expected_delta = 0;
    bool     tracker_active_at_start = false;
};

LeakGuardState& state() {
    static LeakGuardState s;
    return s;
}

// Leak-guard severity policy.
//   warn   (default): emit a single-line stderr summary per leaking test
//                     so regressions are visible in CI logs, but tests
//                     keep passing. Baseline known leaks live in code
//                     today; we want the suite usable while we burn them
//                     down site-by-site.
//   strict          : ADD_FAILURE on any leak above the test's whitelist.
//                     Use for the sequence-stress run (L0.3) and once
//                     the baseline is clean.
//   off             : suppress all output too. For users who just want
//                     gtest signal.
//
// Selected via env var ANDES_LEAK_GUARD={warn,strict,off}. Cached on
// first use so we don't keep re-parsing the env inside OnTestEnd.
enum class GuardMode { Off, Warn, Strict };

GuardMode read_guard_mode() {
    const char* v = std::getenv("ANDES_LEAK_GUARD");
    if (v == nullptr) return GuardMode::Warn;
    if (std::strcmp(v, "strict") == 0) return GuardMode::Strict;
    if (std::strcmp(v, "off") == 0)    return GuardMode::Off;
    return GuardMode::Warn;
}

GuardMode guard_mode() {
    static GuardMode m = read_guard_mode();
    return m;
}

const char* guard_mode_str(GuardMode m) {
    switch (m) {
        case GuardMode::Off:    return "off";
        case GuardMode::Warn:   return "warn";
        case GuardMode::Strict: return "strict";
    }
    return "?";
}

class AndesLeakGuardListener : public ::testing::EmptyTestEventListener {
public:
    void OnTestStart(const ::testing::TestInfo& /*info*/) override {
        auto& s = state();
        if (!leak_guard_tracker_initialized()) {
            // First test in suite typically initialises the tracker inside
            // ensure_allocator_initialized*(). Skip silently rather than
            // counting all of process history as leaks.
            s.tracker_active_at_start = false;
            s.expected_delta = 0;
            return;
        }
        s.tracker_active_at_start = true;
        s.snap_seq = leak_guard_take_snapshot_seq();
        s.expected_delta = 0;
    }

    void OnTestEnd(const ::testing::TestInfo& info) override {
        auto& s = state();
        if (!s.tracker_active_at_start) return;
        const GuardMode mode = guard_mode();
        // In Off mode we skip the diff entirely (avoids the drain side
        // effect of leak_guard_diff_count being observable).
        if (mode == GuardMode::Off) { s.expected_delta = 0; return; }

        uint64_t leaks = leak_guard_diff_count(s.snap_seq, /*max_print=*/8);
        uint64_t expected = s.expected_delta;
        s.expected_delta = 0;

        if (leaks <= expected) {
            if (leaks > 0) {
                std::fprintf(stderr,
                             "[leak_guard] %s.%s: %llu leaks (within whitelist of %llu)\n",
                             info.test_suite_name(), info.name(),
                             static_cast<unsigned long long>(leaks),
                             static_cast<unsigned long long>(expected));
            }
            return;
        }

        if (mode == GuardMode::Strict) {
            ADD_FAILURE() << "[leak_guard] "
                          << info.test_suite_name() << "." << info.name()
                          << " leaked " << leaks << " allocation(s) "
                          << "(expected " << expected
                          << "). See [andes/track] DIFF lines above for details.";
        } else {
            // Warn mode — record on stderr but don't fail the test, so
            // the suite stays green while leaks get burned down site by
            // site. Set ANDES_LEAK_GUARD=strict to escalate.
            std::fprintf(stderr,
                         "[leak_guard] WARN %s.%s leaked %llu allocation(s) "
                         "(expected %llu) — rerun with ANDES_LEAK_GUARD=strict to fail.\n",
                         info.test_suite_name(), info.name(),
                         static_cast<unsigned long long>(leaks),
                         static_cast<unsigned long long>(expected));
        }
    }
};

}  // namespace

void install_leak_guard_listener() {
    static bool installed = false;
    if (installed) return;
    installed = true;
    auto& listeners = ::testing::UnitTest::GetInstance()->listeners();
    listeners.Append(new AndesLeakGuardListener());
    if (leak_guard_enabled()) {
        std::fprintf(stderr, "[leak_guard] installed (ANDES_TRACK_ALLOCS=on, mode=%s)\n",
                     guard_mode_str(guard_mode()));
    } else {
        std::fprintf(stderr,
                     "[leak_guard] installed (no-op — rebuild with -DANDES_TRACK_ALLOCS=ON)\n");
    }
}

void leak_guard_expected_delta(uint64_t expected) {
    state().expected_delta = expected;
}

}  // namespace andes
