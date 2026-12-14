#!/usr/bin/env bash
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
set -euo pipefail
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
export PATH=/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin:$PATH
: "${SET:?}" "${PRE:?}"
for v in c0 c4r40 c1r40; do
  echo "=== ridge ${PRE}${v}"
  mm-neuro run configs/paper/cobe_oasis3/ridge_${PRE}${v}.yaml
done
python tools/cobe_contrast_oasis3.py "$SET"
