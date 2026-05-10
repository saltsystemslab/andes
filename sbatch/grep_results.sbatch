#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=grep_results
#SBATCH --output=grep_results_%j.log
#SBATCH --time=00:05:00

grep -E "\[  FAILED  \]|FAILED" /projects/SaltSystemsLab/hunter/andes/test_results_20260509_150237.txt | head -40
