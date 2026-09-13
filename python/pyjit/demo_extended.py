#!/usr/bin/env python3
"""Extended demo: array output, float32, and filter."""
import andes_pyjit as A

# 1) array output (int): map -> array (no reduce)
r1 = A.array(range(10)).map(lambda x: x * x).run()
e1 = [i * i for i in range(10)]
print(f"[array]  map x*x [0..9]      = {r1}")
print(f"         {'PASS' if r1 == e1 else 'FAIL'} (expect {e1})")

# 2) float32 array output
r2 = A.array([1.0, 2.0, 3.0, 4.0], dtype="float32").map(lambda x: x * 0.5 + 1.0).run()
e2 = [x * 0.5 + 1.0 for x in (1, 2, 3, 4)]
ok2 = len(r2) == 4 and all(abs(a - b) < 1e-5 for a, b in zip(r2, e2))
print(f"[float]  map x*0.5+1 (f32)   = {[round(v,3) for v in r2]}  {'PASS' if ok2 else 'FAIL'}")

# 3) float32 sum reduce
r3 = A.array([float(i) for i in range(1000)], dtype="float32").map(lambda x: x).reduce(lambda a, b: a + b).run()
print(f"[float]  sum floats 0..999   = {r3}  (expect 499500)  {'PASS' if abs(r3 - 499500) < 1.0 else 'FAIL'}")

# 4) filter + reduce (filter on the input element)
N = 100
r4 = A.array(range(N)).filter(lambda x: x % 2 == 0).reduce(lambda a, b: a + b).run()
e4 = sum(x for x in range(N) if x % 2 == 0)
print(f"[filter] sum where x%2==0    = {r4}  (expect {e4})  {'PASS' if r4 == e4 else 'FAIL'}")

# 5) map + filter + reduce
r5 = A.array(range(N)).map(lambda x: x * x).filter(lambda x: x % 3 == 0).reduce(lambda a, b: a + b).run()
e5 = sum(x * x for x in range(N) if x % 3 == 0)
print(f"[m+f+r]  sum x*x where x%3==0 = {r5}  (expect {e5})  {'PASS' if r5 == e5 else 'FAIL'}")

print("done")
