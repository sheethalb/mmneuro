#!/bin/bash
#SBATCH --job-name=mmn_paper
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/paper_%x_%A_%a.out
# Run one paper config per array task: sbatch --array=0-N tools/run_paper_group.sh <group>
# (CPU-only code; Alex's CPU partition still requires a typed GPU token.)
set -euo pipefail
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
GROUP=$1
CFGS=(configs/paper/$GROUP/*.yaml)
CFG=${CFGS[$SLURM_ARRAY_TASK_ID]}
echo "=== $CFG"
/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python -m mm_neuro.runner "$CFG" | { grep -v "train=" || true; }
