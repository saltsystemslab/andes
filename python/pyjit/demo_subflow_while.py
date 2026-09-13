#!/usr/bin/env python3
"""The nested-flow operators: subflow (composition) and while_loop (device-side
iteration, no host round-trip). Bodies are nested Flows over the same arrays."""
import andes


def dec(x):
    return x - 1


def is_pos(x):
    return x > 0


# while_loop: start at 5, loop a body that decrements while value > 0 -> 0.
body = andes.flow([]).for_each(1).transform(dec).close()
r = (andes.flow([]).for_each(1).transform(lambda _: 5).close()
     .while_loop(is_pos, body).transform(lambda x: x).reduce(andes.Sum).run())
print(f"while_loop (dec 5->0): {r} (expect 0) [{'OK' if r == 0 else 'FAIL'}]", flush=True)

# while_loop: start at 100 -> 0
body2 = andes.flow([]).for_each(1).transform(dec).close()
r2 = (andes.flow([]).for_each(1).transform(lambda _: 100).close()
      .while_loop(is_pos, body2).reduce(andes.Sum).run())
print(f"while_loop (dec 100->0): {r2} (expect 0) [{'OK' if r2 == 0 else 'FAIL'}]", flush=True)

# subflow: run a nested flow that produces 7, thread it on.
inner = andes.flow([]).for_each(1).transform(lambda _: 7).close()
r3 = (andes.flow([]).for_each(1).subflow(inner).transform(lambda x: x).reduce(andes.Sum).run())
print(f"subflow (-> 7): {r3} (expect 7) [{'OK' if r3 == 7 else 'FAIL'}]", flush=True)
