# Stop Scopes, Deadlines and Yield

Search-style and long-running flows often need to end early: a find-one-model search is done at the first model, a portfolio stops the losers when one member wins, a benchmark run has a time limit. Andes handles this with **stop scopes** (`andes/utils/stop_token.cuh`, included by `andes/andes.cuh`): cooperative "stop now" signals that a flow's operators and its tasks can observe.

## Scopes form a tree

```cpp
auto all   = andes::stop_source::create();     // root scope
auto group = all.child();                      // a group of flows
auto a     = group.child();                    // one flow
auto b     = group.child();

flow_a.set_stop_token(a);
flow_b.set_stop_token(b);
group.set_deadline_from_now(2000.0);           // the group gets 2 s of device time
a.set_deadline_from_now(500.0);                // a gets 500 ms of it
```

A scope is stopped once it, or any enclosing scope, is stopped or past its deadline. So `b.request_stop()` ends one flow, `group.request_stop()` ends both, `all.request_stop()` ends everything, and each level can carry its own time budget.

| Call | Where | Effect |
|---|---|---|
| `stop_source::create()`, `src.child()` | host | New root / nested scope |
| `src.request_stop()` | host or device | Stop this scope and every scope inside it. From the host the write goes through a non-blocking stream, so it reaches a running flow (start with `launch_tasks_async()`, finish with `wait()`). |
| `src.set_deadline_from_now(ms)` | host | Arm or move this scope's deadline on the device clock (ordered on the default stream: call before launch) |
| `src.stopped(&reason, &skipped)` | host | Whether the scope stopped, why, and how many work items the operators skipped |
| `src.reset()` | host | Clear flag, reason, deadline and skip count (between runs) |
| `src.token()` | host or device | An 8-byte `stop_token` view to pass in arguments or globals |
| `src.destroy()` | host | Free the scope (children first; no flow may still use it) |

`reason` is a `stop_reason`: `requested`, `deadline`, or `ancestor` (an enclosing scope stopped; look there for its reason).

## Scopes follow the flow

`flow.set_stop_token(src)` attaches a scope to a finalized flow. The flow passes it on to everything it launches:

- `.subflow(...)` and `.while_loop(...)` bodies inherit it automatically;
- device subflows inherit it when submitted with `fin.submit_from(ctx, args...)` or `fin.submit_with_future_from(ctx, future, args...)` (the round comes from `ctx` too);
- a subflow or device flow given its own scope (`set_stop_token`) keeps it. Make that scope a `child()` of the parent's to keep the tree.

## What the operators do

| Operator | Once the flow's scope is stopped |
|---|---|
| `frontier` | The controller checks at every round boundary: no further rounds are launched and the buffers are freed (the round in progress finishes). Entries holding `owned_span`s get one release-only pass. |
| `wave` (all forms) | The issuer checks before each batch of up to 32 waves: no further waves are issued (as if the selector or schedule returned 0); waves already issued in the current batch still run. |
| `recurse` | Queued recursive tasks skip the user functor, as if they called `ctx.kill_task()`: no children, no continuation. |

Skipped work is counted in the scope (`stopped(..., &skipped)`). Stopping is cooperative: running work finishes its current entry, phase or slice, results produced before the stop stay valid, and downstream operators see only what completed. The checks sit at round / batch boundaries on purpose: a poll inside the hot frontier and wave kernels cost registers and up to 12% (Smith-Waterman, d4067). Long-running entries should poll `ctx.stop_requested()` themselves.

## Observing a stop inside a task

Every context (`transform`, `filter`, `for_each`, `recurse`, `wave`, `frontier`, ...) has:

| Method | |
|---|---|
| `ctx.stop_requested()` | The poll: true once the flow's scope or an enclosing one is stopped or past its deadline. One load per tree level while nothing is stopped, plus a clock read for levels with a deadline. |
| `ctx.request_stop()` | Stop the flow's scope (e.g. on the first model found) |
| `ctx.get_stop_reason()`, `ctx.get_stop_token()` | Why, and a token to pass on |

```cpp
struct Search {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, State s) {
        for (/* long loop */) {
            if (ctx.stop_requested()) break;          // cooperative early exit
            ...
            if (is_model(s)) { record(s); ctx.request_stop(); break; }
        }
        ...
    }
};
```

## Yield: long-running tasks in slices

A GPU thread cannot be preempted, so a long-running task holds its SM until it returns. `ctx.yield(...)` lets it give the GPU back: the task ends now and is rescheduled with the state it passes, to continue in a later round. Other entries and flows run in between, and every slice boundary is a stop point: when a stop is pending, `yield` reschedules nothing and the task simply ends.

```cpp
struct Solve {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, State s) {
        andes::time_slice slice(200'000);              // 200 us per slice
        while (!finished(s)) {
            step(s);
            if (slice.should_yield(ctx)) {             // slice used up, or a stop request
                ctx.yield(s);                          // continue later (or end, if stopping)
                return wrap();
            }
        }
        ctx.kill_task();
        return wrap();
    }
};
```

| Operator | `yield` form | Rescheduled as |
|---|---|---|
| `frontier` | `ctx.yield(args...)` | a new entry with these args in the next round |
| `recurse` | `ctx.yield(Functor{}, args...)` | a subtask `Functor{}(args...)` |

`yield` returns `true` if the task was rescheduled and implies `kill_task()`: the resumed task carries the work's eventual result downstream. With `.saturate()` coarsening active, a recurse `yield` may run inline like any `ctx.subtask`. A recurse folded into a `.close()` (no reducer) checks the flow's stop scope between the nodes of a folded subtree, so a stop also ends an inline subtree early; a fold into a reduce runs its subtree to completion.

`andes::time_slice(budget_ns, check_every = 1)` reads the clock only every `check_every` calls of `expired()`; `should_yield(ctx)` also checks `ctx.stop_requested()`.

## Resuming at the yield point: `ANDES_CORO_*`

`ctx.yield(state...)` restarts the functor from the top with the saved state. To continue right after the yield instead, write the functor as a stackless coroutine with `andes/utils/coro.cuh` (CUDA device code has no C++20 coroutines). The state struct derives from `andes::coro_state`, whose `pc` records the resume point:

```cpp
struct SearchState : andes::coro_state { uint32_t i; uint64_t best; uint32_t best_len; };

struct Search {
    template<class Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, SearchState st) {
        andes::time_slice slice(200'000);
        ANDES_CORO_BEGIN(st);
            init(st);                                   // runs once
            for (st.i = 0; st.i < RANGE; ++st.i) {
                step(st);
                if (slice.should_yield(ctx)) ANDES_CORO_YIELD(ctx, st);   // resumes at st.i + 1
            }
            ANDES_CORO_YIELD(ctx, st);                  // an unconditional resume point
            verify(st);                                 // runs once, after it
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};
```

| Macro | |
|---|---|
| `ANDES_CORO_BEGIN(st)` / `ANDES_CORO_END()` | Open / close the resumable section |
| `ANDES_CORO_YIELD(ctx, st)` | Frontier entry whose only argument is `st` |
| `ANDES_CORO_YIELD_AS(ctx, st, args...)` | Any form, as `ctx.yield(args...)`: `(ctx, st, st, other_arg)` for a multi-argument frontier entry, `(ctx, st, Functor{}, st)` for recurse |

Each yield saves the resume point, re-enqueues the task with `st` (nothing when a stop is pending) and returns; the resumed task jumps to the line after it. Rules: everything used after a yield lives in `st` (a local with an initializer between `BEGIN` and a yield is a compile error); one yield per source line; yields in the functor body only, not in helpers or a nested `switch`; the functor's return type is spelled out (the yield returns `{}`). `examples/coro_resume.cu` runs 64 time-sliced searches to completion and then under a group deadline.

The same header also forks and joins: `ANDES_CORO_FORK` / `ANDES_CORO_FORK_EACH` (stateful fork; `ANDES_CORO_FORK_AS` in recurse), `ANDES_CORO_SPAWN` / `ANDES_CORO_SPAWN_ANY` + `ANDES_CORO_JOIN` + `ANDES_CORO_RETURN` (fork-join with results, and races with `andes::coro_lost`), `ANDES_CORO_AWAIT`, and `ANDES_CORO_YIELD_OR_SAVE` / `ANDES_CORO_SAVE_IF_STOPPING` with `andes::coro_checkpoint` for save-and-resume on a stop. `examples/coro_features.cu` demonstrates each one; the header comment lists them all.

**Recurse.** Every macro also works in a `.recurse()` functor: re-enqueueing schedules the running functor again as a subtask, so the functor is never named. A suspended task contributes nothing downstream; the copy that finishes the body returns the value the reduce sees. Coroutine subtasks never fold under `.saturate()` (each fork / spawn / resume is a real task); for a plain divide-and-conquer reduction, recurse + reduce + `.saturate()` stays faster.

**Teams (`.block<N>()`).** The N threads of a task run the coroutine together, and every macro is team-collective:

- All N threads must reach each macro, as with a cooperative-groups `sync()`.
- The task suspends, forks or spawns once, using rank 0's `st`.
- The conditions that steer control flow are rank 0's, broadcast over `ctx.get_block_team()`: the `AWAIT` condition, `JOIN`'s continue-or-suspend, and the stop check. Use `andes::coro_lost(ctx, st)`, not `coro_lost(st)`, in a team.
- After a `JOIN`, every thread sees rank 0's results.

Cooperative-groups teams (`get_block_team`, `get_tile_team<M>`) and light teams (`get_light_tile_team<M>`, and `get_full_block_team<N>` when N is the executor block size) work between suspensions as in any functor. With `block_size` 1, the team logic compiles away.

## Deadlines as values: `andes::deadline`

For a deadline that is not a scope (per entry, or passed between kernels), `andes::deadline` (`andes/utils/deadline.cuh`) wraps `%globaltimer`: `deadline::from_now_ms_host(ms)` (host, armed on the device clock), `deadline::from_now_ms(ms)` (device), `expired()`, `remaining_ns()`, `deadline::none()`.

## Feature detection

`andes/version.h` defines `ANDES_HAS_STOP_TOKEN` and `ANDES_HAS_DEADLINE`, so code that must also build against older checkouts can test for them.
