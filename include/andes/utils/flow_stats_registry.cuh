// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_FLOW_STATS_REGISTRY_CUH
#define ANDES_FLOW_STATS_REGISTRY_CUH

// Host-side registry of submitted flows' structure, for the ANDES_STATS report.
//
// A flow's holder chain is a compile-time type known only at submit time (host).
// print_stats() runs later (after launch_tasks, in the Executor) and has no
// access to that type. This tiny singleton bridges the two: submit() renders the
// flow structure to a string and registers it here; print_stats() reads and
// prints the accumulated structures, then clears them for the next launch.
//
// Deliberately dependency-free (pure std) so both the submit path
// (finalized_flow / submit_autotune) and the Executor (task_executor) can
// include it without a circular include. Header-only inline singleton => one
// shared instance across all TUs in the binary.

#include <string>
#include <vector>

namespace andes {

class FlowStatsRegistry {
public:
    static FlowStatsRegistry& instance() {
        static FlowStatsRegistry inst;
        return inst;
    }

    // Register a rendered flow-structure block. De-duplicated: submitting the
    // same flow N times (common) records it once, so the report isn't spammed.
    void register_structure(const std::string& s) {
        for (const auto& e : structures_) if (e == s) return;
        structures_.push_back(s);
    }

    const std::vector<std::string>& structures() const { return structures_; }
    bool  empty() const { return structures_.empty(); }
    void  clear()       { structures_.clear(); }

private:
    FlowStatsRegistry() = default;
    std::vector<std::string> structures_;
};

}  // namespace andes

#endif  // ANDES_FLOW_STATS_REGISTRY_CUH
