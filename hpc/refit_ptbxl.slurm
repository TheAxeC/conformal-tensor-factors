#!/bin/bash
# Replication sets on PTB-XL sub-cohorts (experiments.ptbxl_refit), one array task per entry of REFIT_SETTINGS in
# hpc/paths.sh. Submitted by hpc/run_all.sh as an array job. Writes results/refit_<family>_K<K>L<L>_n<n>.json.
#SBATCH --job-name=ctf-refit-ptbxl
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
read -r -a setting <<< "${REFIT_SETTINGS[$SLURM_ARRAY_TASK_ID]}"
stage_inputs "$CTF_CACHE/ptbxl_median_beats.npz|cache"
# the bootstrap refits run in a pool of SLURM_CPUS_PER_TASK processes, one BLAS thread each
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CTF_CACHE="$SCRATCH/cache" run_module experiments.ptbxl_refit "${setting[@]}"
copy_results
