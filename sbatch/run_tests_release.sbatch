#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_release
#SBATCH --output=andes_release_%j.log
#SBATCH --error=andes_release_%j.err
#SBATCH --time=01:00:00
#SBATCH --nice=1000

# Fast iteration: Release build, no sanitizer. Use for intermediates while the
# pre-push pre-flight run uses run_tests_debug_fresh.sbatch (sanitizer + debug).
set -euo pipefail
module load cuda
module load cmake
cd /projects/SaltSystemsLab/hunter/andes

rm -rf build_release
mkdir build_release && cd build_release
cmake .. -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -10
cd ..

./run_tests.sh build_release
