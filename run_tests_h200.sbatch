#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --gres=gpu:h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_tests
#SBATCH --output=andes_tests_%j.log
#SBATCH --error=andes_tests_%j.err
#SBATCH --time=02:00:00

# Load any required modules (adjust as needed).
# Pin CUDA to 12.8 — the cluster default rolled to 13.2, which dropped
# support for compute_70.  Until EvalGpuArchs is patched to compile its
# probe binary with a supported arch, fall back to 12.x.
module unload cuda 2>/dev/null || true
module load cuda/12.8.0
module load cmake
export GTEST_COLOR=1

# Navigate to project directory
cd /projects/SaltSystemsLab/hunter/andes

mkdir -p build_release
cd build_release
cmake ..
cd ..

# Run the tests
./run_tests.sh --sanitizer build_release

rm -rf build_release
