#!/bin/bash
#SBATCH --job-name=mmn_ignition
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/ignition_%x_%A_%a.out
# Intrinsic ignition per subject, 20 subjects per array task (CPU only; Alex's CPU partition still
# requires a typed GPU token). Usage: sbatch --array=0-N tools/run_ignition.sh <features config>
set -eu
export OMP_NUM_THREADS=2
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
S=$(( SLURM_ARRAY_TASK_ID * 20 ))
/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python -m mm_neuro.cli ignition "$1" --start $S --end $((S + 20))
