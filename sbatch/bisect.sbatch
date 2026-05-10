#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=bisect
#SBATCH --output=bisect_%j.log
#SBATCH --error=bisect_%j.err
#SBATCH --time=00:30:00
set -euo pipefail
module load cuda
cd /projects/SaltSystemsLab/hunter/andes/build_release_main

run_filter() {
    local label="$1"
    local filter="$2"
    echo "===== $label : filter=$filter ====="
    compute-sanitizer --tool memcheck --error-exitcode 0 \
        ./correctness_tests/task_executor_tests --gtest_filter="$filter" 2>&1 \
        | grep -E "RUN|OK|FAILED|cudaErrorLaunch" | tail -20
    echo
}

# Just one prior test
run_filter "ExecutorDefer + Future" "*ExecutorDeferMechanism*:*FutureChaining*"
# All flow result tests + Future
run_filter "FinalizedFlow* + Future" "*FinalizedFlow*:*ExecutorDeferMechanism*:*FutureChaining*"
# All TaskPath + flow result + Future
run_filter "TaskPath + above" "*TaskPath*:*FinalizedFlow*:*ExecutorDeferMechanism*:*FutureChaining*"
# Without billion-thread tests
run_filter "skip stress" "*FutureChaining*:-*Billion*:-*Million*:-*Stress*:-*Benchmark*"
