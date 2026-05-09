#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --job-name=check_perf
#SBATCH --output=check_perf_%j.log
#SBATCH --error=check_perf_%j.err
#SBATCH --time=01:00:00

set -euo pipefail
module load cuda
module load cmake
cd /projects/SaltSystemsLab/hunter/andes
rm -rf build_release
mkdir build_release && cd build_release
cmake .. -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3
cmake --build . --parallel $(nproc) --target task_executor_tests 2>&1 | tail -3
echo "----- task_executor_tests under compute-sanitizer -----"
compute-sanitizer --tool memcheck --error-exitcode 0 ./correctness_tests/task_executor_tests --gtest_filter='*Future*' 2>&1 | grep -E "RUN|OK|FAILED|cudaError|ERROR SUMMARY"
