#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200
#SBATCH --job-name=andes_release_h200
#SBATCH --output=andes_release_h200_%j.log
#SBATCH --error=andes_release_h200_%j.err
#SBATCH --time=00:30:00

set -euo pipefail
module unload cuda 2>/dev/null || true
module load cuda/12.8.0
module load cmake
cd /projects/SaltSystemsLab/hunter/andes

rm -rf build_release_h200
mkdir build_release_h200 && cd build_release_h200
cmake .. -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -10
cd ..

./run_tests.sh build_release_h200
