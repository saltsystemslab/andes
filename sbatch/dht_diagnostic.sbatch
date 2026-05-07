#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:h200
#SBATCH --job-name=dht_diagnostic
#SBATCH --output=dht_diagnostic_%j.log
#SBATCH --error=dht_diagnostic_%j.err
#SBATCH --time=01:00:00
#SBATCH --nice=1000

set -uo pipefail

module unload cuda 2>/dev/null || true
module load cuda/12.8.0
module load cmake

cd /projects/SaltSystemsLab/hunter/andes
nvcc --version

rm -rf build_diag
mkdir -p build_diag
cd build_diag
echo "--- cmake configure ---"
cmake .. 2>&1 | grep -E "(gpu-archs|GPU_ARCHS|Auto|error)" || true
echo "--- build ---"
cmake --build . --parallel "$(nproc)" --target dynamic_hash_table_tests 2>&1 | tail -30
echo "============================================================"
echo "Running dynamic_hash_table_tests under compute-sanitizer (memcheck):"
echo "============================================================"
SANITIZER_RC=0
compute-sanitizer --tool memcheck --print-limit 0 --error-exitcode 99 ./correctness_tests/dynamic_hash_table_tests 2>&1 || SANITIZER_RC=$?
echo "============================================================"
echo "compute-sanitizer exit code: $SANITIZER_RC"
echo "============================================================"
cd ..
rm -rf build_diag

