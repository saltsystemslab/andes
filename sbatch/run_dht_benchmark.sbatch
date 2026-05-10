#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:h200
#SBATCH --job-name=dht_bench
#SBATCH --output=dht_bench_%j.log
#SBATCH --error=dht_bench_%j.err
#SBATCH --time=00:30:00

set -euo pipefail

# Pin CUDA to 12.8 — cluster default rolled to 13.2 which dropped compute_70
# (used by EvalGpuArchs.cmake's auto-detect probe).
module unload cuda 2>/dev/null || true
module load cuda/12.8.0
module load cmake

cd /projects/SaltSystemsLab/hunter/andes

mkdir -p build_bench
cd build_bench
cmake -DCMAKE_BUILD_TYPE=Release .. 2>&1 | tail -20
cmake --build . --parallel "$(nproc)" --target dynamic_hash_table_benchmark 2>&1 | tail -20
cd ..

echo
echo "=== bulk path: 1M / 10M / 100M (pre-sized, CG-tile direct kernel) ==="
./build_bench/correctness_tests/dynamic_hash_table_benchmark
echo
echo "=== bulk path: 100M repeat for stability ==="
./build_bench/correctness_tests/dynamic_hash_table_benchmark bulk 100000000

rm -rf build_bench
