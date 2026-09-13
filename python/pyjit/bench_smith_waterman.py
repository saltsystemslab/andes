"""Port of andes_benchmarks/tests/src/smith_waterman.cu.

Smith-Waterman local alignment DP (scores floored at 0) as an anti-diagonal
wavefront: each .wave() generation computes one anti-diagonal of the L x L score
matrix, one thread per cell, reading up/left/diag from what earlier diagonals
wrote. Waves run strictly in order (sync selector), giving the exact DP. The
per-wave width is the diagonal length (data-dependent width lambda). (The .cu uses
a warp-systolic 32x64 tiling for L=100000; this per-cell anti-diagonal form is the
same recurrence/result at a validatable size.)"""
import random
import andes
import andes_pyjit as A

L = 1000
MATCH, MISMATCH, GAP = 2, -1, -1


def sw(gen, mat, s1, s2):
    i0 = gen - (L - 1)
    if i0 < 0:
        i0 = 0
    i = i0 + andes.tid()
    j = gen - i
    mt = MISMATCH
    if s1[i] == s2[j]:
        mt = MATCH
    best = 0
    if i > 0:
        up = mat[(i - 1) * L + j]
        if up + GAP > best:
            best = up + GAP
    if j > 0:
        left = mat[i * L + (j - 1)]
        if left + GAP > best:
            best = left + GAP
    if i > 0 and j > 0:
        diag = mat[(i - 1) * L + (j - 1)]
        if diag + mt > best:
            best = diag + mt
    elif i == 0 and j == 0:
        if mt > best:
            best = mt
    mat[i * L + j] = best


def cpu_sw(s1, s2):
    H = [[0] * L for _ in range(L)]
    mx = 0
    for i in range(L):
        Hi, Hp = H[i], H[i - 1]
        for j in range(L):
            mt = MATCH if s1[i] == s2[j] else MISMATCH
            best = 0
            if i > 0 and Hp[j] + GAP > best:
                best = Hp[j] + GAP
            if j > 0 and Hi[j - 1] + GAP > best:
                best = Hi[j - 1] + GAP
            if i > 0 and j > 0:
                if Hp[j - 1] + mt > best:
                    best = Hp[j - 1] + mt
            elif i == 0 and j == 0:
                if mt > best:
                    best = mt
            Hi[j] = best
            if best > mx:
                mx = best
    return H, mx


random.seed(1)
s1 = [random.randrange(4) for _ in range(L)]
s2 = [s1[i] if random.random() < 0.7 else random.randrange(4) for i in range(L)]

Hcpu, cpu_max = cpu_sw(s1, s2)

d_mat = A.device_zeros(L * L, dtype="int32")
d_s1 = A.device_array(s1, dtype="int32")
d_s2 = A.device_array(s2, dtype="int32")
andes.flow([d_mat, d_s1, d_s2]).wave(sw, lambda g: min(min(g + 1, L), 2 * L - 1 - g),
                                     2 * L - 1).run()
mat = d_mat.to_host()
gpu_max = max(mat)
mism = sum(1 for i in range(L) for j in range(L) if mat[i * L + j] != Hcpu[i][j])
ok = (gpu_max == cpu_max and mism == 0)
print(f"smith_waterman L={L}: gpu_max={gpu_max} cpu_max={cpu_max} mismatches={mism} "
      f"[{'OK' if ok else 'FAIL'}]  {A.last_gpu_ms():.2f} ms", flush=True)
