#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_tests_debug
#SBATCH --output=andes_tests_debug_%j.log
#SBATCH --error=andes_tests_debug_%j.err
#SBATCH --time=02:00:00
#SBATCH --nice=1000

set -euo pipefail

module load cuda
module load cmake

cd /projects/SaltSystemsLab/hunter/andes

rm -rf build_debug
mkdir build_debug && cd build_debug
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DANDES_DEBUG=ON \
    -DANDES_POISON=ON \
    -DANDES_TRACK_ALLOCS=ON \
    2>&1 | tail -5
cd ..

./run_tests.sh --sanitizer build_debug
