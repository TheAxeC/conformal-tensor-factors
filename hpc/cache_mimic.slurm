#!/bin/bash
# The MIMIC-IV-ECG median-beat cache (experiments.mimic_tensor) on a compute node with 32 cores. Submitted by
# hpc/run_all.sh. The records are read in place, from the zip $MIMIC_ECG_ZIP when it exists and otherwise from the
# downloaded tree $MIMIC_ECG_DIR/files/; record_list.csv is staged, and the cache is written to /local first, then
# copied to $CTF_CACHE/mimic_median_beats.npz.
#SBATCH --job-name=ctf-cache-mimic
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
stage_inputs "$MIMIC_ECG_DIR/record_list.csv|mimic-ecg"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ -f "$MIMIC_ECG_ZIP" ]; then
  MIMIC_ECG_DIR="$SCRATCH/mimic-ecg" MIMIC_ECG_ZIP="$MIMIC_ECG_ZIP" CTF_CACHE="$SCRATCH/cache" \
    run_module experiments.mimic_tensor "$SLURM_CPUS_PER_TASK"
else
  [ -d "$MIMIC_ECG_DIR/files" ] || { echo "ERROR: neither $MIMIC_ECG_ZIP nor $MIMIC_ECG_DIR/files exists" >&2; exit 1; }
  # record_list.csv is read from the staged copy beside a link to the tree
  ln -s "$MIMIC_ECG_DIR/files" "$SCRATCH/mimic-ecg/files"
  MIMIC_ECG_DIR="$SCRATCH/mimic-ecg" MIMIC_ECG_ZIP="$SCRATCH/no.zip" CTF_CACHE="$SCRATCH/cache" \
    run_module experiments.mimic_tensor "$SLURM_CPUS_PER_TASK"
fi
mkdir -p "$CTF_CACHE"
cp "$SCRATCH/cache/mimic_median_beats.npz" "$CTF_CACHE/"
echo "[$(date +%T)] done"
