#!/bin/bash
#SBATCH --job-name=mmn_cli
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/_jobs/cli_%j.out
# End-to-end check of the mm-neuro command: list, check, run (with figures), stratify a finished
# run; then confirm every standard output file exists.
set -eu
cd /home/woody/iwi5/iwi5145h/MRI/mm-neuro
BIN=/home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin
CFG=configs/examples/adni_cpm_kfold_stratified.yaml
RUN=work_dirs/examples/adni_cpm_kfold_stratified
echo "=== mm-neuro list"; $BIN/mm-neuro list
echo "=== mm-neuro check"; $BIN/mm-neuro check $CFG
echo "=== mm-neuro run"; $BIN/mm-neuro run $CFG > /dev/null
echo "=== mm-neuro stratify"; $BIN/mm-neuro stratify $RUN --by mean_fd --bins 0 0.2 0.5 10 \
  --covariates /home/woody/iwi5/iwi5145h/MRI/rsfmri/data/features_manifest.csv
echo "=== outputs"
missing=0
for f in config.yaml predictions.csv per_group_metrics.csv summary.json stratified_metrics.csv \
         stratified_by_mean_fd.csv logs/run.log figures/group_metrics_mmse_mmscore.pdf \
         figures/pred_vs_true_adas_total13.pdf figures/strata_diagnosis_adas_total13.pdf; do
  if [ -s "$RUN/$f" ]; then echo "ok   $f"; else echo "MISSING $f"; missing=$((missing+1)); fi
done
echo "=== unit tests"; $BIN/python -m pytest -q -p no:cacheprovider
echo "$missing missing output(s)"
