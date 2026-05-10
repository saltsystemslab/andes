#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=diagnose
#SBATCH --output=diagnose_%j.log
#SBATCH --error=diagnose_%j.err
#SBATCH --time=00:30:00
set -euo pipefail
module load cuda
cd /projects/SaltSystemsLab/hunter/andes/build_release_main
compute-sanitizer --tool memcheck \
    --show-backtrace yes \
    --print-limit 50 \
    --error-exitcode 0 \
    ./correctness_tests/task_executor_tests > /tmp/diag.log 2>&1 || true

echo "===== first 'memcheck' precise error before any cudaError ====="
awk '/CUDA API Error|cudaErrorLaunchFailure|Sticky error/{exit} {print}' /tmp/diag.log | tail -150

echo
echo "===== Lines containing memcheck-specific keywords ====="
grep -n -E "memcheck|Invalid global|Invalid shared|Invalid local|Invalid device|out-of-bounds|Misaligned|Read at|Write at|Address" /tmp/diag.log | head -30
