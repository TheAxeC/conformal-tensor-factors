#!/bin/bash
# Replication sets across the PhysioNet 2021 hospitals (experiments.physionet_sites), one array task per entry of
# SITES_SETTINGS in hpc/paths.sh. Submitted by hpc/run_all.sh as an array job. Writes
# results/sites_<family>_K<K>L<L>_n<n>.json.
#SBATCH --job-name=ctf-sites
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
read -r -a setting <<< "${SITES_SETTINGS[$SLURM_ARRAY_TASK_ID]}"
stage_inputs "$CTF_CACHE/physionet2021_median_beats.npz|cache" "$CTF_CACHE/ptbxl_median_beats.npz|cache"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
CTF_CACHE="$SCRATCH/cache" run_module experiments.physionet_sites "${setting[@]}"
copy_results
