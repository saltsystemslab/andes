#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:h200
#SBATCH --job-name=andes_memsafe
#SBATCH --output=andes_memsafe_%j.log
#SBATCH --error=andes_memsafe_%j.err
#SBATCH --time=01:00:00

set -euo pipefail

# The cluster's default `cuda` module loads cuda/13.2, but the GPU driver on
# this node only supports up to CUDA 12.8 — binaries built with cuda/13 may
# segfault on this driver. Load a cuda 12.x version that matches the driver.
module load cuda/12.8 || module load cuda/12.6 || module load cuda/12.4 || module load cuda/12.2 || module load cuda
module load cmake
echo "==== loaded cuda module ===="
which nvcc
nvcc --version

cd /projects/SaltSystemsLab/hunter/andes

set -e
export GTEST_COLOR=1

# Stale build dir from the previous failed run will have detected SM 70 in
# its CMake cache; nuke it so the new -DGPU_ARCHS=90 is picked up.
# Stale build dir from a prior cuda-toolkit version pollutes CMake cache.
rm -rf build_memsafe
mkdir -p build_memsafe
cd build_memsafe
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGPU_ARCHS=90 \
    -DGTEST_GPU_ARCHS=90 \
    -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DANDES_POISON=ON \
    -DANDES_TRACK_ALLOCS=ON \
    -DANDES_TRACK_MIN_ALLOC=64 \
    -DANDES_TRACK_LOAD_FACTOR=1
cd ..

# Run the suite with the new memory-safety flags. No --sanitizer; poison
# itself does the OOB checking.
# Full suite: build everything then run via run_tests.sh.
echo "==== nvcc / gpu info ===="
nvcc --version
nvidia-smi
echo "==== running full test suite (poison + track on) ===="
stdbuf -oL -eL ./run_tests.sh build_memsafe
