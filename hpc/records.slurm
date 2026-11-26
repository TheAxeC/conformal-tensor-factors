#!/bin/bash
# The per-record data of the first reporting cohort of PTB-XL core K=2 L=2 n=150 (experiments.ptbxl_refit with
# CTF_RECORDS=1, RECORDS_SETTING in hpc/paths.sh). Submitted by hpc/run_all.sh. Writes
# results/refit_core_K2L2_n150_records.json.
#SBATCH --job-name=ctf-records
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
read -r -a setting <<< "$RECORDS_SETTING"
stage_inputs "$CTF_CACHE/ptbxl_median_beats.npz|cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CTF_RECORDS=1 CTF_CACHE="$SCRATCH/cache" run_module experiments.ptbxl_refit "${setting[@]}"
copy_results
