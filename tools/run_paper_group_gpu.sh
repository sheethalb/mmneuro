#!/bin/bash
#SBATCH --job-name=mmn_paper_gpu
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/paper_%x_%A_%a.out
# GPU version of run_paper_group.sh, for the neural-model configs: one config per array task,
# sbatch --array=0-N tools/run_paper_group_gpu.sh deep. One A40, as the rsfmri originals ran:
# models/neural.py is single-GPU code (no DataParallel), so it uses exactly the GPU requested.
set -euo pipefail
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
GROUP=$1
CFGS=(configs/paper/$GROUP/*.yaml)
CFG=${CFGS[$SLURM_ARRAY_TASK_ID]}
echo "=== $CFG"
nvidia-smi --query-gpu=name --format=csv,noheader
/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python -m mm_neuro.runner "$CFG" | { grep -v "train=" || true; }
