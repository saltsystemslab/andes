#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200
#SBATCH --job-name=show_err
#SBATCH --output=show_err_%j.log
#SBATCH --error=show_err_%j.err
#SBATCH --time=00:05:00

cd /projects/SaltSystemsLab/hunter/andes

echo "=== root compile errors from job 6730943 ==="
grep -E "error:|fatal:" andes_release_h200_6730943.log | grep -v "instantiation\|^/.*\.cuh:.*: required" | head -30

echo
echo "=== static_assert messages ==="
grep -A2 "static assertion failed\|static_assert" andes_release_h200_6730943.log | head -40

echo
echo "=== .cu files with errors ==="
grep -E "\.cu:[0-9]+:[0-9]+: error" andes_release_h200_6730943.log | head -10
