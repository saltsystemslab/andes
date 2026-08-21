// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_FLOW_STATS_REGISTRY_CUH
#define ANDES_FLOW_STATS_REGISTRY_CUH

// Host-side registry of submitted flows, broken down per fused task group, for
// the ANDES_STATS report.
//
// A flow's holder chain (and its segmentation into fused task groups) is a
// compile-time type known only at submit time (host). print_stats() runs later
// (after launch_tasks, in the Executor) and has no access to that type. At
// submit the flow is enumerated group-by-group: each group's holders are
// rendered to text and its kernel is determined statically (typed_reduce /
// typed_close / generic) along with the block size the kernel launches with.
// print_stats() reads these entries and attaches the measured occupancy per
// group (typed kernels from the device capture, generic from a host query).
//
// Deliberately dependency-free (pure std) so both the submit path
// (finalized_flow) and the Executor (task_executor) can include it without a
// circular include. Header-only inline singleton => one shared instance.

#include <string>
#include <vector>
#include <utility>

namespace andes {

// One fused task group: the "block of tasks" the report attaches stats to.
struct FlowGroupEntry {
    std::string holders;       // rendered holder lines for this group (indented)
    int         kernel_kind;   // ChainKernelKind: 0=reduce, 1=close, 2=generic
    unsigned    launch_block;  // block size the group's kernel launches with
};

struct FlowEntry {
    std::vector<FlowGroupEntry> groups;
};

class FlowStatsRegistry {
public:
    static FlowStatsRegistry& instance() {
        static FlowStatsRegistry inst;
        return inst;
    }

    // Register one flow's per-group breakdown. De-duplicated by `sig` so
    // submitting the same flow N times (common) records it once.
    void register_flow(const std::string& sig, FlowEntry entry) {
        for (const auto& s : sigs_) if (s == sig) return;
        sigs_.push_back(sig);
        flows_.push_back(std::move(entry));
    }

    const std::vector<FlowEntry>& flows() const { return flows_; }
    bool  empty() const { return flows_.empty(); }
    void  clear()       { flows_.clear(); sigs_.clear(); }

private:
    FlowStatsRegistry() = default;
    std::vector<FlowEntry>   flows_;
    std::vector<std::string> sigs_;
};

}  // namespace andes

#endif  // ANDES_FLOW_STATS_REGISTRY_CUH
