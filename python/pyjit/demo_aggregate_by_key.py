#!/usr/bin/env python3
"""The aggregate_by_key operator: group items by key and reduce each group's
values, returned by .run() as a dict {key: reduced_value}. key/value are lambdas
(value=None -> count per key). Keys must avoid the all-ones EmptyKey sentinel, so
use non-negative keys."""
import andes

# 1) count per key (value=None): 1000 items, key = tid % 10 -> each key has 100.
res = andes.flow([]).for_each(1000).aggregate_by_key(lambda x: andes.tid() % 10).run()
expect = {k: 100 for k in range(10)}
ok = res == expect
print(f"abk count (tid%10): {dict(sorted(res.items()))} [{'OK' if ok else 'FAIL'}]",
      flush=True)

# 2) sum reduce over an array: group a[tid] by residue mod 7, sum the values.
N = 500
data = list(range(N))
d = andes.device_array(data, dtype="int64")
res2 = (andes.flow([d]).for_each(N)
        .transform(lambda v, a: a[andes.tid()])
        .aggregate_by_key(lambda x: x % 7,
                          value=lambda x: x,
                          reduce=andes.Sum, capacity=16).run())
expect2 = {}
for t in data:
    expect2[t % 7] = expect2.get(t % 7, 0) + t
ok2 = res2 == expect2
print(f"abk sum (mod 7): keys={len(res2)} match={ok2} [{'OK' if ok2 else 'FAIL'}]",
      flush=True)

# 3) max reduce: group tid by tid%4, value=tid, reduce Max.
res3 = (andes.flow([]).for_each(N)
        .aggregate_by_key(lambda x: andes.tid() % 4,
                          value=lambda x: andes.tid(),
                          reduce=andes.Max, capacity=8).run())
expect3 = {}
for t in range(N):
    expect3[t % 4] = max(expect3.get(t % 4, t), t)
ok3 = res3 == expect3
print(f"abk max (mod 4): {dict(sorted(res3.items()))} "
      f"expect {dict(sorted(expect3.items()))} [{'OK' if ok3 else 'FAIL'}]", flush=True)
