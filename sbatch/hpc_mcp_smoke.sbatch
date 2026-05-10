#!/bin/bash
#SBATCH --partition=gpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:h200
#SBATCH --job-name=hpc_mcp_smoke
#SBATCH --output=hpc_mcp_smoke_%j.log
#SBATCH --error=hpc_mcp_smoke_%j.err
#SBATCH --time=00:02:00

set -euo pipefail

module load cuda
module load cmake

cd /projects/SaltSystemsLab/hunter/andes

hostname
date -u +%FT%TZ
echo "hpc-mcp smoke test starting"
sleep 20
echo "hpc-mcp smoke test ok"
