#!/usr/bin/env python3
"""Isolate the data-dependent for_each (fan-out count computed from the value)."""
import andes

# T1: a data-dependent for_each as the SOURCE must raise (andes can't honor a
# runtime DIMS at the source; the guard prevents silently-wrong counts).
try:
    andes.flow([]).for_each(lambda s: 3).transform(lambda _: 1).reduce(andes.Sum).run()
    print("T1 datadep-source guard : NO ERROR [FAIL]", flush=True)
except ValueError:
    print("T1 datadep-source guard : raised ValueError [OK]", flush=True)

# T3: mid-chain data-dependent for_each reading the threaded value (child i -> i+1 kids)
r3 = (andes.flow([]).for_each(4).transform(lambda _: andes.tid())
      .for_each(lambda x: x + 1).transform(lambda _: 1).reduce(andes.Sum).run())
print(f"T3 midchain datadep     : {r3} (expect 10) [{'OK' if r3 == 10 else 'FAIL'}]", flush=True)

# T4: fixed source, then data-dependent mid-chain by popc (mirrors n-queens row 0->1)
full = 31

def fcount(x):
    return andes.popc((~x) & full)

r4 = (andes.flow([]).for_each(1).transform(lambda _: 0)          # one empty board (0)
      .for_each(fcount).transform(lambda _: 1).reduce(andes.Sum).run())
print(f"T4 popc datadep         : {r4} (expect 5) [{'OK' if r4 == 5 else 'FAIL'}]", flush=True)
