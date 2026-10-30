// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file lazy_seed.cuh
 * @brief Host-side queue of seed (submit) launches deferred to launch_tasks().
 *
 * With ANDES_LAZY_SEED, submit() records its seed kernel launch here instead of
 * issuing it. launch_tasks() issues the pending seeds in submit order; the LAST
 * one runs in "run mode": it opens round 2's inline-launch slot so a Group-0
 * for_each can launch its typed child directly (no queue round trip), and it
 * tail-launches the round-0 controller only if anything was queued or deferred
 * (or earlier seeds ran) -- otherwise the run ends with that seed's grid tree.
 * One host launch and the seed -> controller hop leave the critical path.
 */
#ifndef ANDES_LAZY_SEED_CUH
#define ANDES_LAZY_SEED_CUH

#include <functional>
#include <unordered_map>
#include <vector>

#ifndef ANDES_LAZY_SEED
#define ANDES_LAZY_SEED 1
#endif

namespace andes {
namespace lazy_seed {

/// launch(mode): mode 0 = plain seed, 1 = run mode, 2 = run mode that always starts the controller.
using Launch = std::function<void(unsigned int)>;

inline std::vector<Launch>& pending(const void* executor) {
    static std::unordered_map<const void*, std::vector<Launch>> reg;
    return reg[executor];
}

}  // namespace lazy_seed
}  // namespace andes

#endif  // ANDES_LAZY_SEED_CUH
