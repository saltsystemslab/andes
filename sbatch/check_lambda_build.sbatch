#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=check_lambda
#SBATCH --output=check_lambda_%j.log
#SBATCH --error=check_lambda_%j.err
#SBATCH --time=00:05:00

cd /projects/SaltSystemsLab/hunter/andes

echo "=== latest build_debug lambda binary status ==="
ls -la build_debug/correctness_tests/lambda_reducer_tests 2>&1 | head -3

echo
echo "=== compile errors from latest job (6705641) — error lines only, no instantiation ==="
grep -E "error:|fatal:" andes_debug_fresh_6705641.log | grep -v "instantiation" | head -10

echo
echo "=== first 20 lines of error context around 'error:' ==="
grep -A2 -B2 "error:" andes_debug_fresh_6705641.log | head -30
