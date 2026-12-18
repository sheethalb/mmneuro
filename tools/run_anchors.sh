#!/bin/bash
#SBATCH --job-name=mmn_anchors
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/anchors_%j.out
# Reproduce the paper's anchor numbers with mm-neuro, then compare. CPU only (no GPU code);
# Alex's CPU partition still requires a typed GPU token.
set -uo pipefail
FAILED=0
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
PY=/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python
$PY tools/make_adni_adas11_targets.py
for c in configs/anchors/*.yaml; do
  echo "=== $c"; $PY -m mm_neuro.runner "$c" 2>&1 | { grep -v " train=" || true; } || { echo "RUN FAILED: $c"; FAILED=1; }
done
echo "=== A5 in-fold ComBat vs stored harmonized features"; $PY tools/check_combat_anchor.py || FAILED=1
echo "=== unit tests"; $PY -m pytest -q -p no:cacheprovider || FAILED=1
echo "=== anchor comparison"; $PY tools/check_anchors.py || FAILED=1
[ "$FAILED" = 0 ] && echo "ALL ANCHOR STEPS PASSED" || { echo "SOME ANCHOR STEPS FAILED"; exit 1; }
