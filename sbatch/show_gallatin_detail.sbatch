#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_gallatin_detail
#SBATCH --output=show_gallatin_detail_%j.log
#SBATCH --time=00:05:00

FILE=/projects/SaltSystemsLab/hunter/andes/build_debug/_deps/gallatin-src/include/gallatin/allocators/gallatin.cuh

echo "=== Lines 165-230 (kernel definitions) ==="
sed -n '165,230p' "$FILE"
