# Changelog

All notable changes to Andes are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `.smem<N>()` terminal flow modifier: declares a flow's per-launch dynamic
  shared-memory size for the typed fast-path kernels. `.smem<0>()` launches with
  zero dynamic smem to recover full CDP occupancy on Hopper (sm_90). See
  [Occupancy & Shared Memory](docs/concepts/occupancy.md).
- Per-kernel occupancy report under `ANDES_STATS`: achieved vs. possible
  blocks/SM (device-probed), binding-limiter and dynamic-smem-cap warnings,
  and each stage's share of typed GPU-cycles.
- `andes::andes` CMake alias and opt-in `install()` + `find_package(andes)`
  support (header-only bundling; `-DANDES_INSTALL=ON`).
- Device pool auto-sizing: `scoped_runtime` now defaults its pool to a fraction
  of the GPU's free memory (`autosize_pool_bytes()`), floored at the allocator
  minimum and capped, instead of a fixed 16 GiB.
- Larger correctness coverage: large-N typed-reduce (min/max/sum/float),
  aggregate element-identity / empty-input, and a `saturate_tests` suite for the
  recurse→reduce coarsening lever.
- `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and a
  fork-runnable compile-smoke CI workflow.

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

[Unreleased]: https://github.com/SaltSystemsLab/andes/commits/main
