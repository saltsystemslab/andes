#!/usr/bin/env python3
"""N-Queens as an UNROLLED BFS flow — the same structure as the hand-tuned Andes
n_queens demo (for_each(N).transform(place).filter(valid) per row), expressed via
the Python flow builder. Bulk kernels per row instead of a task per node; fusion
of transform+filter is the executor's job. Board = 3 shifted N-bit masks packed
into one long long, with a validity bit (60) carried for the filter."""
import andes

EXPECTED = {8: 92, 9: 352, 10: 724, 11: 2680, 12: 14200, 13: 73712, 14: 365596}


def make_nqueens_flow(n):
    full = (1 << n) - 1

    def place(board):                 # threaded board in, place column tid() of this row
        col = andes.tid()
        ld = board & full
        cols = (board >> 16) & full
        rd = (board >> 32) & full
        free = (~(ld | cols | rd)) & full
        bit = 1 << col
        ok = (free >> col) & 1        # was this column legal? -> validity bit
        nld = ((ld | bit) << 1) & full
        ncol = (cols | bit) & full
        nrd = ((rd | bit) >> 1) & full
        return nld | (ncol << 16) | (nrd << 32) | (ok << 60)

    def valid(board):
        return ((board >> 60) & 1) == 1

    f = andes.flow([])
    f.for_each(n)                     # row 0: N columns
    for r in range(n):
        f.transform(place).filter(valid)
        if r < n - 1:
            f.for_each(n)             # fan the surviving frontier out by N for the next row
    f.transform(lambda b: 1).reduce(andes.Sum)
    return f


def make_recurse(n):                  # single-spawn recurse, for a timing reference
    full = (1 << n) - 1

    def nq(s):
        ld = s & full; cols = (s >> 16) & full; rd = (s >> 32) & full
        if cols == full:
            return 1
        poss = (~(ld | cols | rd)) & full
        while poss != 0:
            bit = poss & (-poss)
            poss = poss ^ bit
            andes.spawn((((ld | bit) << 1) & full) | (((cols | bit) & full) << 16)
                        | ((((rd | bit) >> 1) & full) << 32))
        return 0

    return nq


for N in (11, 12, 13):
    fl = make_nqueens_flow(N).run(seed=0)
    tf = andes.last_gpu_ms()
    rc = andes.recurse(body=make_recurse(N), dtype="int64").run(0)
    tr = andes.last_gpu_ms()
    ok = (fl == rc == EXPECTED[N])
    print(f"N={N}: flow-BFS {tf:7.2f} ms   recurse {tr:7.2f} ms   "
          f"count={fl} (expect {EXPECTED[N]}) [{'OK' if ok else 'FAIL'}]", flush=True)
