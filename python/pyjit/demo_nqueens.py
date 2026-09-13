#!/usr/bin/env python3
"""Dynamic recursion from Python: N-Queens via bitmask backtracking.

Each task spawns ONE child per free column (data-dependent fanout) with
andes.spawn — device-side dynamic parallelism that a fixed child-list can't
express. The state (ld, cols, rd) — three N-bit masks — is packed into one
integer. The SAME body runs on the CPU (recurse_cpu) for validation, then on the
GPU (device recurse). N is captured as a constexpr from the enclosing closure."""
import andes


def make_nqueens(n):
    full = (1 << n) - 1                      # captured constexpr, inlined into CUDA

    def nqueens(s):
        ld   = s & full                      # left diagonal mask (row-shifted)
        cols = (s >> 16) & full              # occupied columns
        rd   = (s >> 32) & full              # right diagonal mask
        if cols == full:                     # all N queens placed -> one solution
            return 1
        poss = (~(ld | cols | rd)) & full    # free squares on this row
        while poss != 0:
            bit  = poss & (-poss)            # lowest free column
            poss = poss ^ bit                # clear it
            nld  = ((ld | bit) << 1) & full
            ncol = (cols | bit) & full
            nrd  = ((rd | bit) >> 1) & full
            andes.spawn(nld | (ncol << 16) | (nrd << 32))
        return 0                             # internal node contributes identity

    return nqueens


EXPECTED = {8: 92, 9: 352, 10: 724, 11: 2680, 12: 14200, 13: 73712}

# Dual-run: validate on the CPU, then run the identical body on the GPU.
N = 11
body = make_nqueens(N)
cpu = andes.recurse_cpu(body, 0)
gpu = andes.recurse(body=body, combine="sum", dtype="int64").run(0)
ok = (cpu == gpu == EXPECTED[N])
print(f"N={N:<3} CPU={cpu:<7} GPU={gpu:<7} expected={EXPECTED[N]:<7} "
      f"[{'OK' if ok else 'FAIL'}]  {andes.last_gpu_ms():.2f} ms", flush=True)

# GPU-only scale (CPU tree too large to enumerate in Python at these sizes).
for N in (12, 13):
    gpu = andes.recurse(body=make_nqueens(N), combine="sum", dtype="int64").run(0)
    ok = (gpu == EXPECTED[N])
    print(f"N={N:<3} GPU={gpu:<7} expected={EXPECTED[N]:<7} "
          f"[{'OK' if ok else 'FAIL'}]  {andes.last_gpu_ms():.2f} ms", flush=True)
