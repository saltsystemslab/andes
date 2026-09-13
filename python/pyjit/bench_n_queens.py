#!/usr/bin/env python3
"""Port of andes_benchmarks/tests/src/andes_n_queens.cu.

Level-synchronous (wavefront BFS) N-Queens via the .frontier() operator: expand
the first N-LEAF rows one row per frontier round (each partial board fans out its
valid columns into the next wave), then finish the last LEAF rows per board with a
register-resident bitmask DFS. State (cur,left,right,round) packed into one long
long; completions accumulated into an atomic counter. Canonical config is N=15
(2279184 solutions). (Row-0 mirror symmetry is dropped for simplicity, so this
does the full board — same count, ~2x the work of the symmetry-optimized .cu.)"""
import andes
import andes_pyjit as A

EXPECTED = {12: 14200, 13: 73712, 14: 365596, 15: 2279184}


def make_frontier(n, leaf):
    M = (1 << n) - 1
    EXPAND = n - leaf

    def nq(state, counter):
        cur = state & M
        left = (state >> 16) & M
        right = (state >> 32) & M
        rnd = (state >> 48) & 63
        if rnd == EXPAND:                    # deep leaf: register-stack DFS
            cols_st = andes.iarray(leaf + 1)
            ld_st = andes.iarray(leaf + 1)
            rd_st = andes.iarray(leaf + 1)
            poss_st = andes.iarray(leaf + 1)
            sp = 0
            cnt = 0
            cols_st[0] = cur
            ld_st[0] = left
            rd_st[0] = right
            poss_st[0] = (~(cur | left | right)) & M
            while sp >= 0:
                poss = poss_st[sp]
                if poss == 0:
                    sp = sp - 1
                    continue
                bit = poss & (-poss)
                poss_st[sp] = poss - bit
                ncv = cols_st[sp] | bit
                nlv = (ld_st[sp] | bit) << 1
                nrv = (rd_st[sp] | bit) >> 1
                nposs = (~(ncv | nlv | nrv)) & M
                if andes.popc(ncv) == (n - 1):   # penultimate: popc = last placements
                    cnt = cnt + andes.popc(nposs)
                    continue
                if nposs == 0:
                    continue
                sp = sp + 1
                cols_st[sp] = ncv
                ld_st[sp] = nlv
                rd_st[sp] = nrv
                poss_st[sp] = nposs
            andes.atomic_add(counter, 0, cnt)
            andes.kill()
            return 0
        valid = (~(cur | left | right)) & M      # expand one row into the next wave
        ncnt = andes.popc(valid)
        if ncnt > 0:
            base = andes.reserve(ncnt)
            idx = 0
            while valid != 0:
                p = valid & (-valid)
                valid = valid - p
                ncur = cur | p
                nleft = ((left | p) << 1) & M
                nright = ((right | p) >> 1) & M
                child = ncur | (nleft << 16) | (nright << 32) | ((rnd + 1) << 48)
                andes.write(base + idx, child)
                idx = idx + 1
        andes.kill()
        return 0

    return nq


for N, leaf, cap in [(13, 9, 1 << 22), (14, 10, 1 << 22), (15, 10, 1 << 23)]:
    counter = andes.device_array([0], dtype="int32")
    andes.flow([counter]).frontier(make_frontier(N, leaf), cap).run(seed=0)
    r = counter.to_host()[0]
    e = EXPECTED[N]
    print(f"n_queens N={N}: {r} (expect {e}) "
          f"[{'OK' if r == e else 'FAIL'}]  {A.last_gpu_ms():.2f} ms", flush=True)
