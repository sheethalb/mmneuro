#!/bin/bash
#SBATCH --job-name=mmn_check
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/check_paper_%j.out
# Compare mm-neuro paper reruns with stored rsfmri results (CPU only).
# Usage: sbatch tools/run_check_paper.sh <group> [group ...]
set -eu
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python tools/check_paper.py "$@"
