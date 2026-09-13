#!/usr/bin/env python3
"""Deep-leaf n-queens matching the andes_artifact algorithm: enumerate the first
`cutoff` rows as subproblems (fan-valid BFS, first row uses only N/2 columns =
symmetry), then each subproblem runs a SERIAL iterative bitmask DFS (local stack)
counting completions, and the total is doubled (symmetry). Even N only."""
import andes

EXPECTED = {8: 92, 10: 724, 12: 14200, 14: 365596, 16: 14772512}


def make_deep(n, cutoff):
    full = (1 << n) - 1
    half = n // 2

    def place0(_):                 # row 0: place column tid (0..half-1) — symmetry
        col = andes.tid()
        p = 1 << col
        return p | (((p << 1) & full) << 16) | (((p >> 1) & full) << 32)

    def fcount(board):             # fan out only valid columns for this row
        cur = board & full; left = (board >> 16) & full; right = (board >> 32) & full
        return andes.popc((~(cur | left | right)) & full)

    def place(board):              # place the tid-th valid column
        cur = board & full; left = (board >> 16) & full; right = (board >> 32) & full
        valid = (~(cur | left | right)) & full
        i = andes.tid()
        m = valid
        j = 0
        while j < i:
            m = m & (m - 1)
            j = j + 1
        p = m & (-m)
        return (cur | p) | ((((left | p) << 1) & full) << 16) | ((((right | p) >> 1) & full) << 32)

    ssz = (n - cutoff + 2) * 4     # stack sized to the actual DFS depth (less local traffic)

    def dfs(board):                # serial iterative DFS over the remaining rows
        cur = board & full; left = (board >> 16) & full; right = (board >> 32) & full
        stack = [0] * ssz
        top = 0
        valid = (~(cur | left | right)) & full
        total = 0
        if valid != 0:
            stack[0] = cur; stack[1] = left; stack[2] = right; stack[3] = valid; top = 4
        while top != 0:
            cur = stack[top - 4]; left = stack[top - 3]; right = stack[top - 2]; valid = stack[top - 1]
            p = valid & (-valid)
            valid = valid - p
            if valid == 0:
                top = top - 4
            else:
                stack[top - 1] = valid
            cur = cur | p
            left = ((left | p) << 1) & full
            right = ((right | p) >> 1) & full
            valid = (~(cur | left | right)) & full
            if andes.popc(cur) == (n - 1):     # penultimate row: popc(valid) last placements
                total = total + andes.popc(valid)
                continue
            if valid == 0:
                continue
            stack[top] = cur; stack[top + 1] = left; stack[top + 2] = right; stack[top + 3] = valid
            top = top + 4
        return total

    f = andes.flow([]).for_each(half)          # row 0 (symmetry: half the columns)
    f.transform(place0)
    for r in range(1, cutoff):                 # rows 1..cutoff-1: fan-valid BFS
        f.for_each(fcount)
        f.transform(place)
    f.transform(dfs)                           # serial DFS the rest, count completions
    return f.reduce(andes.Sum)


for N, cutoff in [(8, 3), (12, 4), (16, 6), (16, 8)]:   # cutoff>=10 OOMs the frontier
    r = make_deep(N, cutoff).run(seed=0) * 2   # x2 for first-row symmetry
    e = EXPECTED[N]
    print(f"N={N:<3} cutoff={cutoff:<2}: {r} (expect {e}) "
          f"[{'OK' if r == e else 'FAIL'}]  {andes.last_gpu_ms():.2f} ms", flush=True)
