#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_wrap_err
#SBATCH --output=show_wrap_err_%j.log
#SBATCH --error=show_wrap_err_%j.err
#SBATCH --time=00:05:00

cd /projects/SaltSystemsLab/hunter/andes

echo "=== compile errors from job 6725180 (root cause only) ==="
grep -E "error:|fatal:" andes_release_h200_6725180.log | grep -v "instantiation\|^/.*\.cuh:.*: required\|^/.*\.cu:" | head -30

echo
echo "=== first .cu file with errors ==="
grep -E "\.cu:.*error:" andes_release_h200_6725180.log | head -10
