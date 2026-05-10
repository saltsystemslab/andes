#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_gallatin
#SBATCH --output=show_gallatin_%j.log
#SBATCH --time=00:05:00

echo "=== Finding boot_shared_block_container ==="
grep -rn "boot_shared_block_container" /projects/SaltSystemsLab/hunter/andes/build_debug/_deps/ 2>/dev/null | grep -v "\.o:" | head -20

echo ""
echo "=== Surrounding context ==="
FILE=$(grep -rl "boot_shared_block_container" /projects/SaltSystemsLab/hunter/andes/build_debug/_deps/ 2>/dev/null | grep "\.cuh\|\.cu\|\.h" | head -1)
echo "File: $FILE"
grep -n "boot_shared_block_container\|namespace " "$FILE" 2>/dev/null | head -30
