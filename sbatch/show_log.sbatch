#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --job-name=show_log
#SBATCH --output=show_log_%j.log
#SBATCH --error=show_log_%j.err
#SBATCH --time=00:02:00

set -euo pipefail
cd /projects/SaltSystemsLab/hunter/andes
echo "===== Per-suite OK count, run 6676897 ====="
awk '
  /Running:/ { suite=$2; next }
  /\[       OK \]/ { ok[suite]++ }
  /\[  FAILED  \]/ { failed[suite]++ }
  END { for (s in ok) printf "%-30s ok=%d\n", s, ok[s]+0 }
' andes_tests_6676897.log
echo
echo "===== task_executor_tests crash slice ====="
awk '/Running: task_executor_tests/,/Running: [^t]/' andes_tests_6676897.log | grep -E "RUN|OK|FAILED|cudaErrorLaunchFailure" | head -60
