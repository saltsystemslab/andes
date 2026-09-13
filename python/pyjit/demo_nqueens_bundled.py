#!/usr/bin/env python3
"""Bundled dynamic spawn: andes.spawn(count, state) reserves all `count` child
slots in ONE ctx.subtask(DIMS<1>(count), ...) call (one allocation + one enqueue)
instead of `count` separate spawns. Each child reads its index with andes.tid()
and selects the i-th free column. Same shape as the native Andes bundled spawn.

Compares single-spawn vs bundled-spawn N-Queens: identical counts, and bundling
cuts the per-child enqueue-atomic traffic."""
import andes

EXPECTED = {8: 92, 9: 352, 10: 724, 11: 2680, 12: 14200, 13: 73712}


def make_single(n):
    """One andes.spawn per free column (variable fanout, one child per call)."""
    full = (1 << n) - 1

    def nqueens(s):
        ld = s & full
        cols = (s >> 16) & full
        rd = (s >> 32) & full
        if cols == full:
            return 1
        poss = (~(ld | cols | rd)) & full
        while poss != 0:
            bit = poss & (-poss)
            poss = poss ^ bit
            nld = ((ld | bit) << 1) & full
            ncol = (cols | bit) & full
            nrd = ((rd | bit) >> 1) & full
            andes.spawn(nld | (ncol << 16) | (nrd << 32))
        return 0

    return nqueens


def make_bundled(n):
    """One bundled andes.spawn(cnt, state): cnt children share the state, each
    picks its i-th free column via andes.tid(). The root (sentinel bit) only
    spawns row-0 children; every other task is a placer that applies its index."""
    full = (1 << n) - 1
    root = 1 << 62

    def nqueens(s):
        ld = s & full
        cols = (s >> 16) & full
        rd = (s >> 32) & full
        if (s & root) == 0:                       # placer: apply my coordinate
            free = (~(ld | cols | rd)) & full
            i = andes.tid()
            m = free
            j = 0
            while j < i:                          # clear i lowest set bits ->
                m = m & (m - 1)                   #   m's lowest bit is the i-th
                j = j + 1
            bit = m & (-m)
            ld = ((ld | bit) << 1) & full
            cols = (cols | bit) & full
            rd = ((rd | bit) >> 1) & full
        if cols == full:
            return 1
        free = (~(ld | cols | rd)) & full
        cnt = andes.popc(free)
        andes.spawn(cnt, ld | (cols << 16) | (rd << 32))   # bundle cnt children
        return 0

    return nqueens


# Correctness: CPU (bundled) == GPU (bundled) == GPU (single) == known count.
N = 11
cpu_b = andes.recurse_cpu(make_bundled(N), (1 << 62))
gpu_b = andes.recurse(body=make_bundled(N), dtype="int64").run(1 << 62)
tb = andes.last_gpu_ms()
gpu_s = andes.recurse(body=make_single(N), dtype="int64").run(0)
ts = andes.last_gpu_ms()
ok = (cpu_b == gpu_b == gpu_s == EXPECTED[N])
print(f"N={N}: cpu(bundled)={cpu_b} gpu(bundled)={gpu_b} gpu(single)={gpu_s} "
      f"expected={EXPECTED[N]} [{'OK' if ok else 'FAIL'}]", flush=True)

# Timing: single-spawn vs bundled-spawn at scale.
for N in (12, 13):
    s = andes.recurse(body=make_single(N), dtype="int64").run(0)
    ts = andes.last_gpu_ms()
    b = andes.recurse(body=make_bundled(N), dtype="int64").run(1 << 62)
    tb = andes.last_gpu_ms()
    ok = (s == b == EXPECTED[N])
    print(f"N={N}: single {ts:7.2f} ms   bundled {tb:7.2f} ms   "
          f"({ts / tb:.2f}x)   count={b} [{'OK' if ok else 'FAIL'}]", flush=True)
