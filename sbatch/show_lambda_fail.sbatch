#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_lambda_fail
#SBATCH --output=show_lambda_fail_%j.log
#SBATCH --error=show_lambda_fail_%j.err
#SBATCH --time=00:05:00

cd /projects/SaltSystemsLab/hunter/andes

echo "=== lambda_reducer_tests test results (FAILED + sanitizer) ==="
grep -E "LambdaReducer|FAILED|ERROR SUMMARY:" andes_debug_fresh_6705774.log | grep -i "lambda\|sanitizer" | head -100
echo
echo "=== specific FAILED test methods ==="
grep -B1 -A3 "\[  FAILED  \]" andes_debug_fresh_6705774.log | head -50
echo
echo "=== first sanitizer block in lambda section ==="
sed -n '/Running: lambda_reducer_tests/,/Running: local_vector_tests/p' andes_debug_fresh_6705774.log | head -150
