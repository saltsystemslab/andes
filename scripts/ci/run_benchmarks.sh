#!/bin/bash
# Nightly CI benchmark job (neu-ci `bench` mode). Runs from the repo root in the
# neu-ci CI checkout. Builds the ci_bench driver, runs it to emit CSVs, and
# renders the README result figures. neu-ci then pulls bench/* into the
# ci-results branch and injects them into the README between markers.
set -euo pipefail

echo "== ci benchmarks: build ci_bench (Release) =="
# ANDES_BENCHMARKS requires ANDES_CORRECTNESS at configure time; we build only
# the ci_bench target, so the test suites don't actually compile.
cmake -S . -B build_bench -DCMAKE_BUILD_TYPE=Release \
      -DANDES_BENCHMARKS=ON -DANDES_CORRECTNESS=ON >/tmp/ci_bench_cfg.log 2>&1 \
  || { tail -30 /tmp/ci_bench_cfg.log; exit 1; }
cmake --build build_bench --parallel "$(nproc)" --target ci_bench

BIN=$(find build_bench -name ci_bench -type f -perm -u+x | head -1)
[ -n "$BIN" ] || { echo "ci_bench binary not found"; exit 1; }

echo "== run ci_bench (writes bench/*.csv) =="
mkdir -p bench
"$BIN" bench
echo "--- CSVs ---"; head -20 bench/*.csv

echo "== render figures (bench/*.png) =="
python3 scripts/ci/plot_bench.py bench

echo "== artifacts =="
ls -l bench/
echo "ci benchmarks OK"
