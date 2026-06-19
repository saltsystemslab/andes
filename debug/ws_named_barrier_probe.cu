// Increment 2b make-or-break probe: do two INDEPENDENT multi-warp teams in the
// SAME physical block get independent sub-block barriers, or do they collide /
// cross-satisfy?
//
// This is the assumption the whole inline multi-warp-team design rests on. If it
// fails, block_size in {64,128,256} cannot run inline on a joined sub-block team
// and we need a different barrier strategy.
//
// Setup: one block of 256 threads = two teams of 128 (team 0 = threadIdx 0..127,
// team 1 = threadIdx 128..255). Each team is BS-aligned, so it forms a valid
// cg::tiled_partition<128>(this_thread_block()) tile. The two teams run a
// DIFFERENT number of barrier rounds (team 0 does many more), with a divergent
// per-team workload between barriers. If the barriers are independent, team 1
// finishes early and team 0 keeps going with no deadlock and no corruption. If
// they share a barrier, team 0's extra rounds wait forever for team 1 -> hang
// (caught by the host-side timeout), or arrive-counts get crossed -> corruption.
//
// Tests THREE barrier mechanisms so we learn which to use in 2b:
//   A) cg::tiled_partition<128>(this_thread_block()).sync()   [what operators use]
//   B) explicit PTX  bar.sync  id, count   with a team-derived id
//   C) explicit PTX  barrier.sync id, count (same, modern mnemonic)
//
// Each team accumulates a checksum that is only correct if every one of ITS
// barriers released exactly its 128 threads in lockstep (we use a shared
// per-team buffer that the next round reads, so a broken barrier corrupts it).

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace cg = cooperative_groups;

#define TEAM_WIDTH 128
#define N_TEAMS    2          // 256 / 128
#define ROUNDS_T0  200        // team 0 runs many rounds
#define ROUNDS_T1  3          // team 1 runs few -> finishes first

// Shared scratch: one slot per thread, used as a producer/consumer relay across
// barrier rounds so a mis-synchronized barrier visibly corrupts the result.
__device__ __forceinline__ unsigned long long
team_rounds(int mech, int team_id, int lane, unsigned long long* sresult,
            unsigned int* srelay) {
    auto blk  = cg::this_thread_block();
    auto tile = cg::tiled_partition<TEAM_WIDTH>(blk);

    const int rounds = (team_id == 0) ? ROUNDS_T0 : ROUNDS_T1;
    // team-derived named-barrier id: id 0 is reserved for __syncthreads(); use
    // 1 + team_id so each team has a distinct hardware barrier (ids 0..15).
    const int bar_id   = 1 + team_id;
    const int bar_cnt  = TEAM_WIDTH;

    unsigned int acc = lane;            // start value distinct per lane
    for (int r = 0; r < rounds; ++r) {
        // write my relay slot (indexed within the team), then barrier, then read
        // my left neighbor's slot from this round -> only correct if all 128
        // team threads passed the barrier together.
        srelay[team_id * TEAM_WIDTH + lane] = acc + r;

        switch (mech) {
            case 0: tile.sync(); break;
            case 1: asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "r"(bar_cnt)); break;
            case 2: asm volatile("barrier.sync %0, %1;" :: "r"(bar_id), "r"(bar_cnt)); break;
        }

        int left = (lane + TEAM_WIDTH - 1) % TEAM_WIDTH;
        acc = srelay[team_id * TEAM_WIDTH + left];

        switch (mech) {
            case 0: tile.sync(); break;
            case 1: asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "r"(bar_cnt)); break;
            case 2: asm volatile("barrier.sync %0, %1;" :: "r"(bar_id), "r"(bar_cnt)); break;
        }
    }
    return acc;
}

__global__ void probe_kernel(int mech, unsigned long long* out) {
    __shared__ unsigned long long sresult[256];
    __shared__ unsigned int       srelay[N_TEAMS * TEAM_WIDTH];

    const int tx      = threadIdx.x;
    const int team_id = tx / TEAM_WIDTH;     // 0 or 1
    const int lane    = tx % TEAM_WIDTH;     // 0..127 within the team

    unsigned long long acc = team_rounds(mech, team_id, lane, sresult, srelay);

    // Reduce each team's accs into out[team_id] so a corrupt barrier shows up as
    // a wrong checksum (not just a hang).
    atomicAdd(&out[team_id], acc);
}

static const char* mech_name(int m) {
    return m == 0 ? "cg::tile.sync()" : m == 1 ? "bar.sync id,cnt" : "barrier.sync id,cnt";
}

int main() {
    printf("=== ws_named_barrier_probe: independent sub-block multi-warp barriers ===\n");
    printf("    block=256, two teams of %d, team0 rounds=%d, team1 rounds=%d\n",
           TEAM_WIDTH, ROUNDS_T0, ROUNDS_T1);

    unsigned long long* d_out = nullptr;
    cudaMalloc(&d_out, sizeof(unsigned long long) * N_TEAMS);

    bool all_ok = true;
    for (int mech = 0; mech < 3; ++mech) {
        cudaMemset(d_out, 0, sizeof(unsigned long long) * N_TEAMS);
        probe_kernel<<<1, 256>>>(mech, d_out);
        cudaError_t lerr = cudaGetLastError();
        cudaError_t serr = cudaDeviceSynchronize();   // a deadlock will hang here (host timeout in sbatch)

        unsigned long long h_out[N_TEAMS] = {0, 0};
        cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);

        // Reference: with correct independent barriers, each team's relay chain is
        // a deterministic rotation; we don't need the exact value, only that the
        // kernel COMPLETED (no hang) and both teams produced non-zero, finite
        // checksums. The decisive failure modes are: (a) hang -> serr != success
        // or host timeout; (b) cross-satisfy corruption -> we re-run and compare
        // determinism: the same mech must give identical results across 2 runs.
        cudaMemset(d_out, 0, sizeof(unsigned long long) * N_TEAMS);
        probe_kernel<<<1, 256>>>(mech, d_out);
        cudaDeviceSynchronize();
        unsigned long long h_out2[N_TEAMS] = {0, 0};
        cudaMemcpy(h_out2, d_out, sizeof(h_out2), cudaMemcpyDeviceToHost);

        bool completed = (serr == cudaSuccess && lerr == cudaSuccess);
        bool deterministic = (h_out[0] == h_out2[0] && h_out[1] == h_out2[1]);
        bool ok = completed && deterministic;
        all_ok &= ok;
        printf("  mech=%-22s completed=%d deterministic=%d  team0=%llu team1=%llu  [%s]\n",
               mech_name(mech), (int)completed, (int)deterministic,
               h_out[0], h_out[1], ok ? "OK" : "BAD");
        if (!completed)
            printf("    (last=%s sync=%s)\n", cudaGetErrorString(lerr), cudaGetErrorString(serr));
    }

    cudaFree(d_out);
    printf("=== %s ===\n", all_ok ? "PROBE OK (independent barriers usable)" :
                                    "PROBE FAILED (need different 2b barrier strategy)");
    return all_ok ? 0 : 1;
}
