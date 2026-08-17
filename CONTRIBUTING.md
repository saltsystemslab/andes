# Contributing to Andes

Thanks for your interest in Andes!

## Current status

Andes is under active development and is **not currently accepting external code
contributions** (pull requests). This may change after the initial public
release — watch the repository for updates.

## What is welcome

- **Bug reports.** Open a [GitHub issue](https://github.com/SaltSystemsLab/andes/issues)
  with a minimal reproducer, your CUDA toolkit version, GPU architecture
  (`-DGPU_ARCHS=...`), and the exact build configuration. A single-file `.cu`
  that reproduces the problem is ideal.
- **Questions and usage feedback.** Open an issue describing what you were trying
  to do and what happened. Please check the [documentation](docs/) and the
  [`examples/`](examples/) first.
- **Documentation errata.** If something in the docs is wrong or out of date,
  an issue pointing at the file and line is very helpful.

## Reporting security issues

Please do not file security-sensitive reports as public issues — see
[SECURITY.md](SECURITY.md).

## Building and testing (for reference)

See [docs/getting-started/installation.md](docs/getting-started/installation.md).
Correctness tests are built and run via `run_tests.sh`; the full description of
the test layout is in [CLAUDE.md](CLAUDE.md).
