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

# Load any required modules (adjust as needed)
module load cuda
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
