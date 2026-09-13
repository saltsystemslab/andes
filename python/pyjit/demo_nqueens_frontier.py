#!/usr/bin/env python3
"""N-Queens matching andes_n_queens_deep.cu, but via the .frontier() operator (it
manages the ping-pong wavefront buffers, so no manual d_bufs). Expand the first
N-LEAF rows as a frontier; finish the last LEAF rows per element with a REGISTER
stack DFS (andes.iarray = int, register-resident). First-row symmetry (even N, x2).
State (cur,left,right,round) packed into one long long; results via an atomic
counter device_array."""
import andes

EXPECTED = {8: 92, 10: 724, 12: 14200, 14: 365596, 16: 14772512}


def make_frontier(n, leaf):
    M = (1 << n) - 1
    HALF = (1 << (n // 2)) - 1          # first row: columns 0..n/2-1 (even n)
    EXPAND = n - leaf

    def nq(state, counter):
        cur = state & M
        left = (state >> 16) & M
        right = (state >> 32) & M
        rnd = (state >> 48) & 63
        if rnd == EXPAND:              # deep leaf: register-stack DFS, count completions
            cols_st = andes.iarray(leaf + 1)
            ld_st = andes.iarray(leaf + 1)
            rd_st = andes.iarray(leaf + 1)
            poss_st = andes.iarray(leaf + 1)
            sp = 0
            cnt = 0
            cols_st[0] = cur; ld_st[0] = left; rd_st[0] = right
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
                if andes.popc(ncv) == (n - 1):     # penultimate: popc(nposs) last placements
                    cnt = cnt + andes.popc(nposs)
                    continue                        # don't push the deepest level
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
        valid = (~(cur | left | right)) & M       # expand one row into the next frontier
        if rnd == 0:
            valid = valid & HALF                  # symmetry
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


for N, leaf, cap in [(14, 10, 1 << 22), (16, 10, 1 << 23), (16, 8, 1 << 24), (16, 12, 1 << 22)]:
    counter = andes.device_array([0], dtype="int32")   # atomicAdd(int*) — count fits in int32
    andes.flow([counter]).frontier(make_frontier(N, leaf), cap).run(seed=0)
    r = counter.to_host()[0] * 2       # x2 first-row symmetry (even N)
    e = EXPECTED[N]
    print(f"N={N:<3} leaf={leaf:<2}: {r} (expect {e}) "
          f"[{'OK' if r == e else 'FAIL'}]  {andes.last_gpu_ms():.2f} ms", flush=True)
