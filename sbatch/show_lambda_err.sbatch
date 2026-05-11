#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_lambda_err
#SBATCH --output=show_lambda_err_%j.log
#SBATCH --error=show_lambda_err_%j.err
#SBATCH --time=00:05:00

set -euo pipefail
cd /projects/SaltSystemsLab/hunter/andes

grep -B2 -A20 "error:\|lambda_reducer" andes_debug_fresh_6703970.log 2>/dev/null | head -300
