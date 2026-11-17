# Changelog

All notable changes to Andes are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases
are not yet tagged in git, so the version headings below are not links.

## [Unreleased]

### Added
- `reduce_by_key` correctness tests (`ReduceByKeyTests` in `scan_sort_tests`):
  few / many keys, the 0xFFFFFFFF key, filter before the reduction; plus
  `ScanTests.AfterGroupU32` / `SortTests.AfterGroupU32`.
- Growable frontier buffers: the capacity functor's value is now a sizing hint;
  a round can grow its buffer by up to `ANDES_FRONTIER_GROWTH_FACTOR` (4) x the
  previous round, from a controller-stocked pool (no allocator calls in the
  frontier kernel).
  Entries that cannot be stored (allocation failure) are dropped, counted
  (`andes::frontier_dropped()`, `ANDES_DEBUG` assert) and never read.
  `ctx.write()` / `ctx.spawn()` return `bool`; new `ctx.try_reserve(n, base)`
  (all-or-nothing), `ctx.reserve_team(team, n)` and
  `ctx.try_reserve_team(team, n, base)` for `.block<N>()` entries.
- `FrontierContext` accessors: `frontier_width()`, `round()`, `next_count()`,
  `next_capacity()`, `initial_capacity()`.
- Stop scopes: `andes::stop_source` / `stop_token`, a tree of cooperative
  stop signals with per-scope `%globaltimer` deadlines (`child()`,
  `request_stop()` from host or device, `set_deadline_from_now()`,
  `stopped(&reason, &skipped)`, `reset()`). Attached with `set_stop_token()`
  on a finalized flow and inherited by its subflows, while bodies and device
  subflows (`DeviceFinalizedFlow::submit_from(ctx, ...)`). Frontier and wave
  stop and free their buffers; queued recurse tasks skip the functor. Every
  context gets `stop_requested()`, `request_stop()`, `get_stop_reason()`,
  `get_stop_token()`.
- Cooperative yield: `ctx.yield(state...)` (frontier) and
  `ctx.yield(Functor{}, state...)` (recurse) end a task and reschedule it from
  the given state, or end it when a stop is pending; `andes::time_slice`
  per-task budgets.
- `andes/utils/coro.cuh`: stackless coroutines for frontier and recurse
  functors (`ANDES_CORO_BEGIN` / `ANDES_CORO_YIELD` / `ANDES_CORO_YIELD_AS` /
  `ANDES_CORO_END`, state derived from `andes::coro_state`): a yielded task
  resumes right after the yield. Example: `examples/coro_resume.cu`.
  Also stateful fork (`FORK` / `FORK_EACH` / `FORK_AS`), fork-join and races
  (`SPAWN` / `SPAWN_ANY` / `JOIN` / `RETURN` / `ABANDON`), `AWAIT`, and
  checkpointing (`YIELD_OR_SAVE` / `SAVE_IF_STOPPING`, `andes::coro_checkpoint`).
  In `.block<N>()` stages every macro is team-collective (one continuation per
  task, rank 0's state, broadcast decisions).
- Coroutine macros work in `.recurse()` functors (re-enqueue via the running
  functor); coroutine subtasks never fold under `.saturate()`.
- Fix: under `.saturate()` folding, a node that called `kill_task()` no longer
  contributes its own return value (only its folded children), matching the
  unfolded result.
- Frontier contexts gain `get_light_tile_team<N>()` and
  `get_full_block_team<N>()` (the latter for `.block<executor block size>()`).
- `andes::deadline` device-clock deadline values.
- `ANDES_RECURSE_HEARTBEAT_NS` (opt-in, default off): heartbeat promotion of
  folded recursion; `andes::heartbeat_splits()`.
- `andes::owned_span<T>`: reference-counted variable-length frontier entry
  argument, released by the frontier after the entry runs.
- `andes/utils/warp.cuh`: `andes::warp::compact`, `compact_local`, `argmax`,
  `argmin`, `first_lane` / `last_lane`, `find_first` / `find_last`, warp
  scans and sum, `lane0_write` / `lane0_run`.
- Feature macros in `andes/version.h` (`ANDES_HAS_RUNTIME`,
  `ANDES_HAS_STOP_TOKEN`, ...).
- `ConcurrentVector`: published appends for readers concurrent with writers (`Published` template flag, `push_back_published`, `published_size`, `try_read`, `for_each_published`) and `reserve(n)`.
- `andes::runtime` / `basic_runtime<ExecT>` with a chainable `runtime_config`:
  one object builds the executor and the Gallatin pool from a single memory
  budget; `flow(rt)`, `rt.launch_tasks()`, `rt.make_executor<E>(cfg)`.
- `.scan(reducer)` (exclusive prefix scan, decoupled look-back), `.sort()`
  (stable LSD radix sort on 32-bit keys, optional 4-byte value) and
  `.reduce_by_key(reducer)` flow operators.
- Multi-function waves: `.wave(A, a_sel, B, b_sel, ...)` (fixed cycle) and
  `.wave(wave_phases(A, B, ...), schedule)` with `WaveStep{fn, n}`; each
  function gets its own phase kernel and a one-warp issuer batches launches.
- Flow timeline profiler in `ANDES_STATS` (busy/idle time, idle-gap
  attribution, per-round breakdown), with `ANDES_STATS_QUIET`,
  `ANDES_STATS_CSV`, controller phase markers and the opt-in
  `ANDES_STATS_TASKTIME` per-task duration histograms.
- `ANDES_DISABLE_AUTOTUNE` compiles the JIT autotune driver out for faster
  builds.
- `ANDES_GALLATIN_{SEGMENT,MIN,MAX}_BYTES` override the Gallatin geometry.
- `WaveContext::get_full_block_team<BS>()` lightweight whole-block team.
- `andes/version.h` with `ANDES_VERSION*` macros.
- Compile-contract tests (`ctest -L compile_fail`).

### Changed
- `.scan()`, `.sort()` (produce kernels) and `.reduce_by_key()` run every
  producer of a thread's items before staging them (shared tile, key/value
  buffers, hash inserts). A store between producers pinned the next user load
  behind it (a generic pointer may alias it), serializing the loads: radix tree
  100M 12.6 -> 12.2 ms, reduce_by_key 64M/1K keys -23%, filtered sort -6%
  (d4067).
- **Breaking:** the public `FrontierContext` fields `frontier_width`,
  `next_buffer`, `next_count` and `next_capacity` are replaced by the accessor
  methods above (`next_count()` now returns the count, not a pointer).
- Single-function waves with a light or static selector run on the
  multi-function machinery (`ANDES_WAVE_SINGLE_VIA_MULTI`, default 1); a
  first step of 0 now ends the wave and forwards the args instead of
  dropping the flow.
- `ctx.smem_alloc_block()` in a block-size-1 task is a compile-time error.
- Intermediate rounds are cheaper: a typed `for_each -> transform -> close`
  stage takes one controller round instead of three, statically simple
  continuations are chained without a queue hop, and `CloseMetadata` is
  elided where the close's group allows it.
- Flows of arbitrary length: the TaskPath type machinery resolves at constant
  template depth (previously about 12-16 stages).
- Lazy seeding: `submit()` defers the seed kernel to `launch_tasks()`.
- Executor kernels are preloaded at build time (`ANDES_NO_PRELOAD=1` restores
  lazy loading).
- Strided batched tail launch for waves; batched enqueue for spawn bundles;
  `.saturate()` runtime auto-knee for recurse coarsening.
- Team shared-memory allocation broadcasts an offset, keeping pointers in the
  shared address space.
- Allocator wrappers are compiled once per translation unit, and core headers
  no longer include `gpu_error/log.cuh` (shorter compile times).
- Warp-cooperative slow path in `add_task` when a pool block is not yet
  published.

### Fixed
- `.scan()` / `.sort()` / `.reduce_by_key()` after another group of the same
  flow failed to compile (missing intermediate-result specializations).
- `ConcurrentVector<void>` (named by the flow type tracer for a not-yet-deduced
  aggregate element) no longer fails to instantiate: member signatures use a
  placeholder element type for `void`.
- `.recurse().saturate()` into a reduce with a legacy accumulator reducer
  (atomic `operator()(ctx, value)`, no static `combine`): the inline fold drove
  a local reducer instance, i.e. atomics on local memory, and returned wrong
  totals (e.g. 1024 instead of 2^16). Only static-combine reducers fold now;
  others take the normal spawn path.
- Frontier overflow: entries past the capacity were silently dropped, and the
  next round still launched over the full reserved count, reading past the
  end of the buffer. The buffers now grow, and a failed growth is clamped and
  counted.
- Exponential cudafe++ compile time on long flow chains (20+ stages).
- Dropped result on an elided queued close; stage-chain links now respect
  the per-round inline-launch budget.
- Typed reduce compiled out its block combine (one global atomic per
  element); the default is now a barrier-free per-block commit.
- `TaskPath` use-after-free when a second flow was finalized; the device
  `TaskPath` is now built once per finalized flow.
- Executor construction that runs out of device memory now fails with a
  message instead of returning an unusable executor.
- `[[noreturn]]` shared-memory allocation-failure reporter slowed hot
  `allocate()` paths on sm_120; it is now opt-in (`ANDES_SMEM_FAIL_NORETURN`).
- `typed_kernel_chain_tests` was built but not discovered by `ctest`; a
  configure without a visible GPU now warns before defaulting `GPU_ARCHS`.

## [1.0.0] - 2026-09-14

Initial public release.

### Added
- `andes::andes` CMake alias and opt-in `install()` + `find_package(andes)`
  support (header-only bundling; `-DANDES_INSTALL=ON`).
- Device pool auto-sizing: `scoped_runtime` now defaults its pool to a fraction
  of the GPU's free memory (`autosize_pool_bytes()`), floored at the allocator
  minimum and capped, instead of a fixed 16 GiB.
- Larger correctness coverage: large-N typed-reduce (min/max/sum/float),
  aggregate element-identity / empty-input, and a `saturate_tests` suite for the
  recurse→reduce coarsening lever.
- `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, and `CODE_OF_CONDUCT.md`
  governance files.

### Changed
- CMake: `-rdc`/PIC/compiler mutation and the test/demo/example tree are now
  guarded to top-level builds, so `FetchContent`/`add_subdirectory` consumers
  are unaffected; required nvcc flags and C++20 propagate via the interface
  target.
- CI SSH host/user moved into repository secrets.
- `run_tests.sh` now treats a missing test binary as a failure instead of
  silently skipping it, and runs the determinism/typed-reduce suites that were
  previously built but never executed.

### Fixed
- Gated reachable device `printf` (e.g. `SET_TABLE_SIZE`) behind `ANDES_DEBUG`.
- Autotuner JIT temp files are PID- and `$TMPDIR`-namespaced and cleaned up, so
  concurrent runs on a shared machine no longer collide in `/tmp`.
- Clear, actionable errors when the device pool cannot fit or an executor is
  built before the allocator is initialized (previously a hang / opaque crash).
- Removed internal automation and personal data from the public tree; corrected
  documentation drift (`andes_assert`, `make_reducer`, prerequisites, presets).
