#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:h200
#SBATCH --job-name=run_dht_tests
#SBATCH --output=run_dht_tests_%j.log
#SBATCH --error=run_dht_tests_%j.err
#SBATCH --time=02:00:00

set -euo pipefail

module load cuda
module load cmake

cd /projects/SaltSystemsLab/hunter/andes

module unload cuda 2>/dev/null || true
module load cuda/12.8.0

mkdir -p build_release
cd build_release
cmake .. -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -10
cd ..
./run_tests.sh --sanitizer build_release
rm -rf build_release
