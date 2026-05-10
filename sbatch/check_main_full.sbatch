#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=main_full
#SBATCH --output=main_full_%j.log
#SBATCH --error=main_full_%j.err
#SBATCH --time=00:30:00
set -euo pipefail
module load cuda
module load cmake
cd /projects/SaltSystemsLab/hunter/andes/build_release_main
echo "===== full task_executor_tests on MAIN under sanitizer ====="
compute-sanitizer --tool memcheck --error-exitcode 0 ./correctness_tests/task_executor_tests 2>&1 | grep -E "RUN|OK|FAILED|cudaError|ERROR SUMMARY" | head -120
