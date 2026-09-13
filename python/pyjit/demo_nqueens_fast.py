#!/usr/bin/env python3
"""Faster n-queens via DATA-DEPENDENT for_each: fan out only the valid columns
(popc(free)) instead of all N then filter. Same structure as the hand-tuned
n_queens_bitboard.cu. Compares plain fan-all-N BFS vs fan-valid BFS."""
import andes

EXPECTED = {11: 2680, 12: 14200, 13: 73712}


def make_all(n):                       # fan ALL N columns, filter invalid (baseline)
    full = (1 << n) - 1

    def place(board):
        col = andes.tid()
        ld = board & full; cols = (board >> 16) & full; rd = (board >> 32) & full
        free = (~(ld | cols | rd)) & full
        bit = 1 << col
        ok = (free >> col) & 1
        return (((ld | bit) << 1) & full) | (((cols | bit) & full) << 16) \
            | ((((rd | bit) >> 1) & full) << 32) | (ok << 60)

    def valid(board):
        return ((board >> 60) & 1) == 1

    f = andes.flow([]).for_each(n)
    for r in range(n):
        f.transform(place).filter(valid)
        if r < n - 1:
            f.for_each(n)
    return f.transform(lambda b: 1).reduce(andes.Sum)


def make_valid(n):                     # fan only VALID columns (data-dependent for_each)
    full = (1 << n) - 1

    def fcount(board):                 # per-item fan-out = number of free columns
        ld = board & full; cols = (board >> 16) & full; rd = (board >> 32) & full
        return andes.popc((~(ld | cols | rd)) & full)

    def place(board):                  # place the tid-th free column (no filter needed)
        ld = board & full; cols = (board >> 16) & full; rd = (board >> 32) & full
        valid = (~(ld | cols | rd)) & full
        i = andes.tid()
        m = valid
        j = 0
        while j < i:
            m = m & (m - 1)            # clear i lowest set bits -> m's lowest is the i-th
            j = j + 1
        bit = m & (-m)
        return (((ld | bit) << 1) & full) | (((cols | bit) & full) << 16) \
            | ((((rd | bit) >> 1) & full) << 32)

    # Row 0 fan-out is data-INDEPENDENT (empty board has exactly N free columns),
    # so use a fixed for_each(n) source; rows 1+ fan popc(free) mid-chain.
    f = andes.flow([]).for_each(n)
    for r in range(n):
        f.transform(place)
        if r < n - 1:
            f.for_each(fcount)
    return f.transform(lambda b: 1).reduce(andes.Sum)


for N in (11, 12, 13):
    ra = make_all(N).run(seed=0); ta = andes.last_gpu_ms()
    rv = make_valid(N).run(seed=0); tv = andes.last_gpu_ms()
    ok = (ra == rv == EXPECTED[N])
    print(f"N={N}: fan-all {ta:7.2f} ms   fan-valid {tv:7.2f} ms   ({ta / tv:.2f}x)   "
          f"count={rv} (expect {EXPECTED[N]}) [{'OK' if ok else 'FAIL'}]", flush=True)
