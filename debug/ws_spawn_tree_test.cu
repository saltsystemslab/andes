// Increment 1 functional bring-up for the work-stealing executor.
//
// This does NOT use the Flow front-end (Flow integration is a later increment).
// It drives WorkStealingExecutor directly with a synthetic raw-task spawn tree:
// a root task spawns B children, each child spawns B grandchildren, ... down to
// depth D. Every task atomicAdds a global managed counter, so after the whole
// tree drains the counter must equal the node count of a B-ary tree of depth D.
//
// What this exercises in the executor:
//   - the single global MPMC ring (submit -> fallback_push, pop -> fallback_pop)
//   - the increment-before-publish termination protocol (outstanding_tasks)
//   - the persistent ws_megakernel loop (leader pop + block-collective run +
//     post-run outstanding decrement + termination)
//
// Raw task type is kept at TU scope (NOT in an anonymous namespace) to avoid the
// cudafe1 stub-generator footgun with anon-namespace + heavy templates (see
// project memory: feedback_cudafe_anon_ns).

#include <andes/core/work_stealing_executor.cuh>
#include <andes/core/task_base.cuh>
#include <andes/utils/global_allocator.cuh>
#include <gpu_error/transfer.cuh>

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <new>  // placement new for on-device task construction

using namespace andes;

using WSExec = andes::WorkStealingExecutor<andes::GpuTaskBase*, 256>;

// ---------------------------------------------------------------------------
// Synthetic spawn-tree task.
//
// Single-thread task (n_threads_in_task = 1, block_size = 1). On run():
//   (1) atomicAdd(node_counter, 1)
//   (2) if depth > 0, allocate `branch` children (depth-1) via the global
//       allocator and submit() each — submit() bumps outstanding BEFORE the
//       child is visible, closing the termination race.
// The megakernel destroy()s + global_free()s the task after run() returns.
// ---------------------------------------------------------------------------
struct SpawnTreeTask : public andes::GpuTaskBase {
    WSExec*                   exec;          ///< device executor pointer
    unsigned long long*       node_counter;  ///< managed counter (atomicAdd target)
    uint32_t                  branch;        ///< children per node (B)
    uint32_t                  depth;         ///< remaining depth (0 == leaf)

    __host__ __device__ SpawnTreeTask(WSExec* e, unsigned long long* counter,
                                      uint32_t b, uint32_t d)
        : andes::GpuTaskBase(/*n_threads=*/1, /*blocks=*/1),
          exec(e), node_counter(counter), branch(b), depth(d) {}

    __device__ bool run(andes::smem_allocator /*allocator*/, uint32_t /*epoch_token*/,
                        uint64_t /*tid*/, uint32_t /*block_id*/) override {
        // (1) count this node.
        atomicAdd(node_counter, 1ull);

        // (2) spawn children, if any.
        if (depth > 0) {
            for (uint32_t i = 0; i < branch; ++i) {
                void* mem = andes::global_malloc(sizeof(SpawnTreeTask));
                SpawnTreeTask* child =
                    new (mem) SpawnTreeTask(exec, node_counter, branch, depth - 1);
                exec->submit(child, /*epoch_token=*/0);
            }
        }
        return false;  // single-shot task
    }

    __device__ void destroy() override { /* nothing to free beyond the task itself */ }
    __device__ bool ready() const override { return true; }
};

// ---------------------------------------------------------------------------
// Seed kernel: allocate + submit the root task on-device (so the root pointer
// lives in device memory the megakernel can run, and outstanding is bumped via
// the same submit() path the children use).
// ---------------------------------------------------------------------------
__global__ void seed_root(WSExec* exec, unsigned long long* counter,
                          uint32_t branch, uint32_t depth) {
    if (gpu_error::get_tid() != 0) return;
    void* mem = andes::global_malloc(sizeof(SpawnTreeTask));
    SpawnTreeTask* root = new (mem) SpawnTreeTask(exec, counter, branch, depth);
    exec->submit(root, /*epoch_token=*/0);
}

// Node count of a B-ary tree of `depth` levels below the root (root == depth D):
// for branch b, depth d -> 1 + b + b^2 + ... + b^d = (b^(d+1) - 1) / (b - 1)
// (and == d + 1 when b == 1).
static unsigned long long expected_nodes(uint32_t branch, uint32_t depth) {
    if (branch == 1) return (unsigned long long)depth + 1;
    unsigned long long total = 0, level = 1;
    for (uint32_t d = 0; d <= depth; ++d) {
        total += level;
        level *= branch;
    }
    return total;
}

static bool run_case(const char* label, uint32_t branch, uint32_t depth) {
    unsigned long long expected = expected_nodes(branch, depth);

    // Phase 3a has no intake spill yet, so a single skewed shard must be able to
    // hold the whole workload — size BOTH per-SM ring and intake to the node
    // count (generously padded). generate_on_device rounds up to a power of two.
    uint64_t cap = expected * 2ull + 1024ull;

    // resident_blocks = 0 -> auto (min(2*num_sms, occupancy*num_sms)).
    WSExec* exec = WSExec::generate_on_device(/*resident_blocks=*/0,
                                              /*ring_capacity=*/cap,
                                              /*intake_capacity=*/cap);
    cudaDeviceSynchronize();

    unsigned long long* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(unsigned long long));
    *d_counter = 0ull;
    cudaDeviceSynchronize();

    seed_root<<<1, 1>>>(exec, d_counter, branch, depth);
    cudaDeviceSynchronize();

    exec->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long got = *d_counter;
    bool ok = (got == expected);
    printf("  %-14s B=%-3u D=%-3u -> nodes=%-12llu expected=%-12llu  [%s]\n",
           label, branch, depth, got, expected, ok ? "PASS" : "FAIL");

    cudaFree(d_counter);
    WSExec::free_on_device(exec);
    return ok;
}

int main() {
    printf("=== ws_spawn_tree_test (work-stealing Increment 1) ===\n");

    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();

    bool all_ok = true;
    all_ok &= run_case("binary-deep",  2, 10);  // 2^11 - 1 = 2047 nodes
    all_ok &= run_case("wide-shallow", 8,  3);  // 1+8+64+512 = 585 nodes
    all_ok &= run_case("chain",        1, 50);  // 51 nodes (degenerate, no fan-out)
    all_ok &= run_case("ternary",      3,  7);  // (3^8 - 1)/2 = 3280 nodes

    andes::free_global_allocator();

    printf("=== %s ===\n", all_ok ? "ALL PASS" : "SOME FAILED");
    return all_ok ? 0 : 1;
}
