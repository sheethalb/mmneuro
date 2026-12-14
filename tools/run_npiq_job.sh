#!/bin/bash
#SBATCH --job-name=mmn_npiq
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/npiq_%j.out
# CPU-only NPI-Q steps (cohort build, mm-neuro runs, contrast); the gres token is Alex's
# required typed token on its CPU partition, no GPU code runs. Usage: sbatch tools/run_npiq_job.sh <cmd...>
set -eu
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
export PATH=/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin:$PATH
"$@"
