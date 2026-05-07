#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:h200
#SBATCH --job-name=run_dht_benchmark_h200
#SBATCH --output=run_dht_benchmark_h200_%j.log
#SBATCH --error=run_dht_benchmark_h200_%j.err
#SBATCH --time=02:00:00
#SBATCH --nice=1000

set -uo pipefail

module unload cuda 2>/dev/null || true
module load cuda/12.8.0
module load cmake

cd /projects/SaltSystemsLab/hunter/andes

rm -rf build_bench
mkdir -p build_bench
cd build_bench
echo "--- cmake configure ---"
cmake .. 2>&1 | grep -E "(gpu-archs|GPU_ARCHS|Auto|error|Error)" || true
echo "--- build dynamic_hash_table_tests + benchmark ---"
cmake --build . --parallel "$(nproc)" --target dynamic_hash_table_tests dynamic_hash_table_benchmark 2>&1 | tail -40
echo "============================================================"
echo "(1) Running dynamic_hash_table_tests under compute-sanitizer (memcheck)"
echo "============================================================"
SANITIZER_RC=0
compute-sanitizer --tool memcheck --print-limit 0 --error-exitcode 99 ./correctness_tests/dynamic_hash_table_tests 2>&1 || SANITIZER_RC=$?
echo "Sanitizer exit code: $SANITIZER_RC"
echo "============================================================"
echo "(2) Running benchmark sweep (NO sanitizer, each size in its own process)"
echo "============================================================"
for case in "1000000 1024" "10000000 1024" "25000000 1024" "50000000 1024" "100000000 1024" "100000000 134217728"; do
    echo "------------------------------------------------------------"
    echo "Running: dynamic_hash_table_benchmark $case"
    echo "------------------------------------------------------------"
    ./correctness_tests/dynamic_hash_table_benchmark $case || echo "    [exit $?]"
done
echo "============================================================"
cd ..
rm -rf build_bench

