#!/bin/bash
# The sensitivity grid on PTB-XL (experiments.ptbxl_refit with an anchor count and a number of scaling refits), one
# array task per entry of GRID_SETTINGS in hpc/paths.sh. Submitted by hpc/run_all.sh as an array job. Writes
# results/refit_<family>_K<K>L<L>_n150_an<anchors>_b<refits>.json.
#SBATCH --job-name=ctf-grid
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
read -r -a setting <<< "${GRID_SETTINGS[$SLURM_ARRAY_TASK_ID]}"
stage_inputs "$CTF_CACHE/ptbxl_median_beats.npz|cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CTF_CACHE="$SCRATCH/cache" run_module experiments.ptbxl_refit "${setting[@]}"
copy_results
