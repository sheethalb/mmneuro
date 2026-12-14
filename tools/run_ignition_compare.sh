#!/bin/bash
#SBATCH --job-name=mmn_ign_cmp
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/ignition_compare_%j.out
# Summaries per subject, then the group tests, for ADNI and OASIS-3 (CPU only).
set -eu
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
PY=/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python
for c in adni oasis3; do
  $PY -m mm_neuro.cli ignition configs/paper/ignition/${c}_features.yaml --summarize
  $PY -m mm_neuro.cli compare configs/paper/ignition/${c}_compare.yaml
done
echo "=== unit tests"; $PY -m pytest -q -p no:cacheprovider
