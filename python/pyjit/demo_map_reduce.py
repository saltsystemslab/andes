#!/usr/bin/env python3
"""Demo: run Python lambdas on the GPU via Andes (source-JIT). Pure-Python (no
numpy). Run on a GPU host with nvcc + a configured andes build dir."""
import andes_pyjit as A

N = 100_000
xs = list(range(N))

# 1) sum of (x*2 + 1) — int64 accumulation (default) so it doesn't overflow
r1 = A.array(xs).map(lambda x: x * 2 + 1).reduce(lambda a, b: a + b).run()
e1 = sum(x * 2 + 1 for x in xs)
print(f"sum(x*2+1)      = {r1}  (expect {e1})  {'PASS' if r1 == e1 else 'FAIL'}")

# 2) max of (x % 97) — reducer object carries identity+combine+atomic together
r2 = A.array(xs, dtype="int64").map(lambda x: x % 97).reduce(A.Max).run()
print(f"max(x%97)       = {r2}  (expect 96)  {'PASS' if r2 == 96 else 'FAIL'}")

# 3) sum of a branchy map body (ternary), int64
r3 = A.array(xs).map(lambda x: x if x % 2 == 0 else 0).reduce(lambda a, b: a + b).run()
e3 = sum(x for x in xs if x % 2 == 0)
print(f"sum(x if even)  = {r3}  (expect {e3})  {'PASS' if r3 == e3 else 'FAIL'}")

print("done")
