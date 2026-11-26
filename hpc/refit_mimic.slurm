#!/bin/bash
# Replication sets on MIMIC-IV-ECG sub-cohorts (experiments.mimic_refit), one array task per entry of REFIT_SETTINGS
# in hpc/paths.sh. Submitted by hpc/run_all.sh as an array job with at most MIMIC_LANES tasks at once. Writes
# results/refit_mimic_<family>_K<K>L<L>_n<n>.json.
#SBATCH --job-name=ctf-refit-mimic
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
read -r -a setting <<< "${REFIT_SETTINGS[$SLURM_ARRAY_TASK_ID]}"
stage_inputs "$CTF_CACHE/mimic_median_beats.npz|cache" "$MIMIC_ECG_DIR/machine_measurements.csv|mimic-ecg"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MIMIC_ECG_DIR="$SCRATCH/mimic-ecg" CTF_CACHE="$SCRATCH/cache" run_module experiments.mimic_refit "${setting[@]}"
copy_results
