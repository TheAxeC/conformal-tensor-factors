#!/bin/bash
# The PTB-XL median-beat cache (experiments.ptbxl_tensor) from the raw PTB-XL 1.0.3 records, on a compute node.
# Submitted by hpc/run_all.sh, which gives the resources of hpc/paths.sh. Reads $PTBXL_DIR (ptbxl_database.csv and
# records100/, staged to /local) and writes $CTF_CACHE/ptbxl_median_beats.npz.
#SBATCH --job-name=ctf-cache-ptbxl
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
stage_inputs "$PTBXL_DIR/ptbxl_database.csv|ptb-xl" "$PTBXL_DIR/records100|ptb-xl"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PTBXL_DIR="$SCRATCH/ptb-xl" CTF_CACHE="$SCRATCH/cache" run_module experiments.ptbxl_tensor
mkdir -p "$CTF_CACHE"
cp "$SCRATCH/cache/ptbxl_median_beats.npz" "$CTF_CACHE/"
echo "[$(date +%T)] done"
