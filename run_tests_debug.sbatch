#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_debug_tests
#SBATCH --output=andes_debug_tests_%j.log
#SBATCH --error=andes_debug_tests_%j.err
#SBATCH --time=02:00:00

module load cuda
module load anaconda3
module load intel/mkl-2025.0

conda activate /projects/SaltSystemsLab/zikun/env
export GTEST_COLOR=1

cd /projects/SaltSystemsLab/hunter/andes

# Create debug build directory
mkdir -p build_debug
cd build_debug
cmake .. -DCMAKE_BUILD_TYPE=Debug -DANDES_DEBUG=ON
cd ..

# Run tests from debug build
./run_tests.sh --sanitizer build_debug

# Clean up debug build
rm -rf build_debug
