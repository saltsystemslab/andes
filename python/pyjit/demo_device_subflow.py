#!/usr/bin/env python3
"""The device_subflow operator: build + launch a nested Flow ON-DEVICE per item,
threading its reduce result to the next stage (via a DeviceFuture). The inner flow
must end in .reduce. Built over the same arrays as the outer flow."""
import andes

# inner: for_each(10) -> tid+1 -> reduce(sum) = 55; outer doubles it -> 110.
inner = (andes.flow([]).for_each(10)
         .transform(lambda v: andes.tid() + 1)
         .reduce(andes.Sum))
got = (andes.flow([]).device_subflow(inner)
       .transform(lambda x: x * 2)
       .reduce(andes.Sum).run())
print(f"device_subflow 2*sum(1..10): {got} (expect 110) [{'OK' if got == 110 else 'FAIL'}]",
      flush=True)

# inner reduces an array; outer adds a constant. sum(0..99)=4950, +50 -> 5000.
data = list(range(100))
d = andes.device_array(data, dtype="int64")
inner2 = (andes.flow([d]).for_each(len(data))
          .transform(lambda v, a: a[andes.tid()])
          .reduce(andes.Sum))
got2 = (andes.flow([d]).device_subflow(inner2)
        .transform(lambda x: x + 50)
        .reduce(andes.Sum).run())
print(f"device_subflow sum(0..99)+50: {got2} (expect 5000) [{'OK' if got2 == 5000 else 'FAIL'}]",
      flush=True)
