#!/bin/bash
# The PhysioNet 2021 median-beat cache (experiments.physionet_tensor) from the raw challenge training set, on a compute
# node. Submitted by hpc/run_all.sh. Reads the six sources of $PHYSIONET2021_DIR/training (staged to /local) and
# writes $CTF_CACHE/physionet2021_median_beats.npz.
#SBATCH --job-name=ctf-cache-physionet
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
inputs=()
for s in chapman_shaoxing cpsc_2018 cpsc_2018_extra georgia ningbo ptb; do
  inputs+=("$PHYSIONET2021_DIR/training/$s|physionet2021/training")
done
stage_inputs "${inputs[@]}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PHYSIONET2021_DIR="$SCRATCH/physionet2021" CTF_CACHE="$SCRATCH/cache" run_module experiments.physionet_tensor
mkdir -p "$CTF_CACHE"
cp "$SCRATCH/cache/physionet2021_median_beats.npz" "$CTF_CACHE/"
echo "[$(date +%T)] done"
