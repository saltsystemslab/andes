#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_tests
#SBATCH --output=andes_tests_%j.log
#SBATCH --error=andes_tests_%j.err
#SBATCH --time=02:00:00

# Load any required modules (adjust as needed)
module load cuda
module load anaconda3
module load intel/mkl-2025.0

conda activate /projects/SaltSystemsLab/zikun/env
export GTEST_COLOR=1

# Navigate to project directory
cd /projects/SaltSystemsLab/hunter/andes

mkdir -p build
cd build
cmake ..
cd ..

# Run the tests
./run_tests.sh --sanitizer build
