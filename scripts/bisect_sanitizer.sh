#!/bin/bash
# Per-commit test for `git bisect run`. Builds demos/n_queens_frontier
# and runs it under compute-sanitizer. Exit 0 = good (sanitizer
# completes cleanly), 1 = bad (timeout/hang/sanitizer error).

set -uo pipefail

# Run from the repo root regardless of where `git bisect run` invokes us.
cd "$(git rev-parse --show-toplevel)" || exit 125

# Skip commits that can't even configure/build (treat as bisect-skip).
mkdir -p build_bisect && cd build_bisect
if ! cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_ARCHS=120 -DGTEST_GPU_ARCHS=120 > /tmp/bisect_cmake.log 2>&1; then
    echo "BISECT: cmake configure failed at $(git rev-parse --short HEAD)"
    cd ..
    exit 125  # 125 = git bisect skip
fi

if ! cmake --build . --target n_queens_frontier -j 64 > /tmp/bisect_build.log 2>&1; then
    echo "BISECT: build failed at $(git rev-parse --short HEAD)"
    cd ..
    exit 125
fi

BIN=./demos/n_queens_frontier
if [ ! -x "$BIN" ]; then
    echo "BISECT: binary missing at $(git rev-parse --short HEAD)"
    cd ..
    exit 125
fi

# Run under sanitizer with a 120-second timeout. Non-sanitizer execution
# completes in <30ms; under sanitizer it should finish within a couple of
# minutes max. Anything longer = the hang we're hunting.
SAN_OUT=/tmp/bisect_san.log
timeout 120 compute-sanitizer --tool memcheck --error-exitcode 99 "$BIN" > "$SAN_OUT" 2>&1
rc=$?
cd ..

SHA=$(git rev-parse --short HEAD)
if [ "$rc" = "124" ]; then
    echo "BISECT: HANG at $SHA (timeout 120s)"
    exit 1
elif [ "$rc" = "99" ]; then
    echo "BISECT: SAN_ERROR at $SHA"
    exit 1
elif [ "$rc" = "0" ]; then
    echo "BISECT: PASS at $SHA"
    exit 0
else
    echo "BISECT: rc=$rc (treating as skip) at $SHA"
    exit 125
fi
