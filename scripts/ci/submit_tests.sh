#!/bin/bash
# Usage: submit_tests.sh [--sanitizer]
# Submits run_tests.sh to an H200 SLURM node and blocks until complete.
# Prints full test output. Exits 0 on pass, 1 on failure.

set -e

SANITIZER_FLAG=""
JOB_LABEL="ci_tests"
if [[ "$1" == "--sanitizer" ]]; then
    SANITIZER_FLAG="--sanitizer"
    JOB_LABEL="ci_sanitizer"
fi

WORKDIR=$(pwd)
BUILD_DIR="${WORKDIR}/build_ci_$$"
LOG_FILE="${WORKDIR}/.ci_test_$$.log"
ERR_FILE="${WORKDIR}/.ci_test_$$.err"

SBATCH_SCRIPT=$(mktemp /tmp/ci_XXXXXX.sh)
cat > "$SBATCH_SCRIPT" << SBATCH_EOF
#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --gres=gpu:h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --job-name=${JOB_LABEL}
#SBATCH --output=${LOG_FILE}
#SBATCH --error=${ERR_FILE}
#SBATCH --time=02:00:00

module load cuda
module load cmake
export GTEST_COLOR=1

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${WORKDIR}"
cd "${WORKDIR}"

bash run_tests.sh ${SANITIZER_FLAG} "${BUILD_DIR}"
SBATCH_EOF

JOB_ID=$(sbatch --parsable "$SBATCH_SCRIPT")
rm -f "$SBATCH_SCRIPT"

if [[ -z "$JOB_ID" ]]; then
    echo "ERROR: sbatch submission failed"
    exit 1
fi

echo "Submitted SLURM job $JOB_ID (${JOB_LABEL})"

# Poll until job leaves the queue
while true; do
    STATE=$(squeue -j "$JOB_ID" -h -o "%T" 2>/dev/null || true)
    [[ -z "$STATE" ]] && break
    echo "  [$JOB_ID] $STATE"
    sleep 30
done

# sacct gives the real exit code after the job disappears from squeue
EXIT_CODE=$(sacct -j "$JOB_ID" --format=ExitCode --noheader -n 2>/dev/null \
    | head -1 | awk -F: '{print $1}' | tr -d '[:space:]')
EXIT_CODE=${EXIT_CODE:-1}  # default to failure if sacct returns nothing

echo ""
echo "=== Test Output ==="
cat "$LOG_FILE" 2>/dev/null || echo "(log file not found: ${LOG_FILE})"
if [[ -s "$ERR_FILE" ]]; then
    echo "=== Stderr ==="
    cat "$ERR_FILE"
fi

rm -f "$LOG_FILE" "$ERR_FILE"
rm -rf "$BUILD_DIR"

if [[ "$EXIT_CODE" == "0" ]]; then
    echo "Tests PASSED"
    exit 0
else
    echo "Tests FAILED (exit code: $EXIT_CODE)"
    exit 1
fi
