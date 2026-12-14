#!/bin/bash
#SBATCH --job-name=mmn_agree
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/agree_%j.out
# FC agreement between preprocessing pipelines (CPU only; Alex's CPU partition still requires a
# typed GPU token), then the unit tests. Usage: sbatch tools/run_agreement.sh <config.yaml>
set -eu
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
PY=/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python
$PY -m mm_neuro.cli agree "$1"
echo "=== unit tests"; $PY -m pytest -q -p no:cacheprovider
