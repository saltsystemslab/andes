// saturate<W>() — automatic recurse coarsening (Lever B).
//
// A recurse stage spawns a child task per subproblem. Once the live recurse
// frontier (concurrent recursive tasks in a round) reaches width W,
// `.saturate<W>()` makes `ctx.subtask` fold each child's subtree inline on one
// thread — via the downstream reduce's reducer — instead of spawning. Your
// recurse functor is UNCHANGED: no serial base case. W tracks machine width, so
// one value carries across all input sizes. `.saturate_range<lo,hi>()` autotunes it.
//
// This example sums the leaves of a binary tree of depth D (== 2^D) two ways and
// checks they agree. Based on correctness_tests' saturate suite.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

// Each internal node spawns two children; a leaf contributes 1. The functor is
// identical whether or not .saturate<W>() is attached.
struct LeafCountTree {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(LeafCountTree{}, depth - 1);
            ctx.subtask(LeafCountTree{}, depth - 1);
            return 0ull;      // internal nodes contribute the reducer identity
        }
        return 1ull;          // leaves contribute 1
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    const uint64_t depth = 12;                 // 2^12 = 4096 leaves

    auto* exec = Exec::generate_on_device(/*n_queues*/20, /*tasks_per_queue*/1 << 15,
                                          /*pool_blocks*/2048, /*slots_per_block*/256);

    auto handle = flow(exec)
        .recurse(LeafCountTree{})
        .saturate<512>()                        // coarsen once 512 tasks are live
        .deterministic_reduce(sum_reducer<uint64_t>())
        .finalize_with_result()
        .submit(depth);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t leaves = handle.get();
    std::printf("saturate<512>: leaves = %llu (expected %llu)\n",
                (unsigned long long)leaves, 1ull << depth);

    // Note: no Exec::free_on_device(exec) here — the scoped_runtime owns the
    // executor (generate_on_device registered it) and frees it on scope exit.
    // Calling free_on_device *and* letting the scope free would double-free.
    return (leaves == (1ull << depth)) ? 0 : 1;
}
