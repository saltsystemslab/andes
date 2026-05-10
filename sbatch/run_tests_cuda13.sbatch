#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_cuda13
#SBATCH --output=andes_cuda13_%j.log
#SBATCH --error=andes_cuda13_%j.err
#SBATCH --time=02:00:00
#SBATCH --nice=1000

set -euo pipefail
module load cuda/13.2
module load cmake
cd /projects/SaltSystemsLab/hunter/andes

rm -rf build_cuda13
mkdir build_cuda13 && cd build_cuda13
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    2>&1 | tail -10
cd ..

./run_tests.sh build_cuda13
