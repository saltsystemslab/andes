#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_lambda
#SBATCH --output=show_lambda_%j.log
#SBATCH --error=show_lambda_%j.err
#SBATCH --time=00:05:00

set -euo pipefail
cd /projects/SaltSystemsLab/hunter/andes

echo "=== look for lambda_reducer in latest log ==="
grep -E "lambda_reducer|LambdaReducerTest" andes_debug_fresh_6705451.log | head -50

echo
echo "=== checking if binary exists ==="
ls -la build_debug/correctness_tests/lambda_reducer_tests 2>/dev/null || echo "BINARY NOT FOUND"
