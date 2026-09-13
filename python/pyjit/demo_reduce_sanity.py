#!/usr/bin/env python3
"""Minimal fixed-for_each + reduce sanity on the persistent context."""
import andes

r = andes.flow([]).for_each(1000).transform(lambda _: andes.tid()).reduce(andes.Sum).run()
exp = sum(range(1000))
print(f"sum(tid, 1000) = {r} (expect {exp}) [{'OK' if r == exp else 'FAIL'}]", flush=True)

# two-row fixed for_each + reduce (no filter): 1000 * 3 items each -> count via +1
r2 = (andes.flow([]).for_each(5).transform(lambda _: andes.tid())
      .for_each(3).transform(lambda x: 1).reduce(andes.Sum).run())
print(f"count(5*3) = {r2} (expect 15) [{'OK' if r2 == 15 else 'FAIL'}]", flush=True)
