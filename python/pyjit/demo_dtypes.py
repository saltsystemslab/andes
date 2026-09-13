#!/usr/bin/env python3
"""Data-type coverage: float64 (double), uint32, uint64 — plus the close() flow
operator (fan-out join)."""
import andes

# ---- float64 (double): sum / max / min, dual-run ----
data = [i * 0.5 - 1000.0 for i in range(100000)]
d = andes.device_array(data, dtype="float64")


def sq(i, a):
    return a[i] * a[i] + 1.0


for red, name in [(andes.Sum, "sum"), (andes.Max, "max"), (andes.Min, "min")]:
    cpu = andes.for_each_reduce_cpu(len(data), sq, [d], reduce=red, dtype="float64")
    gpu = andes.for_each_reduce_p(len(data), sq, arrays=[d], reduce=red, dtype="float64")
    ok = abs(cpu - gpu) <= 1e-6 * max(1.0, abs(cpu))
    print(f"float64 {name}: CPU={cpu:.4f} GPU={gpu:.4f} [{'OK' if ok else 'FAIL'}]", flush=True)

# ---- uint64 sum, uint32 max ---- (for_each_reduce_p bodies must be defs)
def ident(i, a):
    return a[i]


u = list(range(200000))
du = andes.device_array(u, dtype="uint64")
gu = andes.for_each_reduce_p(len(u), ident, arrays=[du], reduce=andes.Sum, dtype="uint64")
print(f"uint64 sum: {gu} (expect {sum(u)}) [{'OK' if gu == sum(u) else 'FAIL'}]", flush=True)

du32 = andes.device_array([x % 1000 for x in u], dtype="uint32")
gm = andes.for_each_reduce_p(len(u), ident, arrays=[du32], reduce=andes.Max, dtype="uint32")
print(f"uint32 max: {gm} (expect 999) [{'OK' if gm == 999 else 'FAIL'}]", flush=True)

# ---- close() operator: join a fan-out, forward one thread's value ----
# all threads produce 7, so the forwarded value is 7 regardless of which thread.
r = (andes.flow([]).for_each(1000).transform(lambda _: 7)
     .close().transform(lambda x: x * 2).reduce(andes.Sum).run())
print(f"close() forward: {r} (expect 14) [{'OK' if r == 14 else 'FAIL'}]", flush=True)
