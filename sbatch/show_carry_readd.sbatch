#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_carry
#SBATCH --output=show_carry_%j.log
#SBATCH --time=00:05:00

grep -A 60 "Running: carry_readd_tests" /projects/SaltSystemsLab/hunter/andes/test_results_20260509_150237.txt
