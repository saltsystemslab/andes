#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=carry_readd_check
#SBATCH --output=carry_readd_check_%j.log
#SBATCH --error=carry_readd_check_%j.err
#SBATCH --time=00:30:00

set -euo pipefail
module load cuda
module load cmake

cd /projects/SaltSystemsLab/hunter/andes

echo "=== Branch: $(git branch --show-current) / $(git rev-parse --short HEAD) ==="

rm -rf build_carry_check
mkdir build_carry_check && cd build_carry_check
cmake .. -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3
cmake --build . --parallel $(nproc) --target carry_readd_tests 2>&1 | tail -3
cd ..

echo ""
echo "=== WITHOUT sanitizer ==="
./build_carry_check/correctness_tests/carry_readd_tests --gtest_filter=CarryReaddTest.CarryReaddWithForEach 2>&1

echo ""
echo "=== WITH sanitizer ==="
compute-sanitizer --tool memcheck --error-exitcode 0 \
  ./build_carry_check/correctness_tests/carry_readd_tests \
  --gtest_filter=CarryReaddTest.CarryReaddWithForEach 2>&1 | \
  grep -E "RUN|OK|FAILED|Invalid|ERROR SUMMARY|cudaError|assert|Assertion"
