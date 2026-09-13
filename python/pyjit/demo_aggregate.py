#!/usr/bin/env python3
"""The aggregate operator: collect a value from every item into a device vector,
returned by .run() as a Python list. Order is unspecified (concurrent insertion),
so we compare as sorted multisets."""
import andes

# 1) arrayless: fan out N children, collect each child's fan-out index -> {0..N-1}.
N = 1000
got = andes.flow([]).for_each(N).aggregate(lambda v: andes.tid()).run()
ok = sorted(got) == list(range(N))
print(f"aggregate tid [0..{N}): {len(got)} elems, sorted==range [{'OK' if ok else 'FAIL'}]",
      flush=True)

# 2) array + transform + filter: collect squares of the even input elements.
data = list(range(2000))
d = andes.device_array(data, dtype="int64")
got2 = (andes.flow([d]).for_each(len(data))
        .transform(lambda v, a: a[andes.tid()])
        .filter(lambda x: x % 2 == 0)
        .aggregate(lambda x: x * x).run())
expect2 = sorted(x * x for x in data if x % 2 == 0)
ok2 = sorted(got2) == expect2
print(f"aggregate even squares: {len(got2)} elems (expect {len(expect2)}) "
      f"[{'OK' if ok2 else 'FAIL'}]", flush=True)

# 3) float64 aggregate (explicit capacity).
fdata = [i * 0.25 for i in range(500)]
fd = andes.device_array(fdata, dtype="float64")
got3 = (andes.flow([fd]).for_each(len(fdata))
        .transform(lambda v, a: a[andes.tid()] + 1.0)
        .aggregate(lambda x: x, capacity=len(fdata)).run())
ok3 = (sorted(round(x, 6) for x in got3)
       == sorted(round(x + 1.0, 6) for x in fdata))
print(f"aggregate float64: {len(got3)} elems (expect {len(fdata)}) "
      f"[{'OK' if ok3 else 'FAIL'}]", flush=True)
