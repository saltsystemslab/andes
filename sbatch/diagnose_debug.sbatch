#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=diag_dbg
#SBATCH --output=diag_dbg_%j.log
#SBATCH --error=diag_dbg_%j.err
#SBATCH --time=01:00:00
set -euo pipefail
module load cuda
module load cmake
cd /projects/SaltSystemsLab/hunter/andes
rm -rf build_debug
mkdir build_debug && cd build_debug
cmake .. -DANDES_DEBUG=ON 2>&1 | tail -10
echo "----- BUILD -----"
cmake --build . --parallel $(nproc) --target task_executor_tests 2>&1 | tail -10
echo "===== running task_executor_tests with debug + sanitizer ====="
compute-sanitizer --tool memcheck --show-backtrace yes --print-limit 5 --error-exitcode 0 \
    ./correctness_tests/task_executor_tests --gtest_filter='*FinalizedFlowWithResultMultiple*:*FinalizedFlowWithResultReuse*:*ExecutorDeferMechanism*:*FutureChaining*' \
    > /tmp/dbg.log 2>&1 || true
echo "===== relevant lines ====="
grep -nE "RUN|OK|FAILED|cudaError|FATAL|assert|trap|memcheck|Invalid|Memory access" /tmp/dbg.log | head -80
echo
echo "===== full slice from FutureChaining ====="
awk '/FutureChaining/{f=1} f' /tmp/dbg.log | head -300
