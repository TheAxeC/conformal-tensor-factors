#!/bin/bash
# paper.py on a compute node, after every result job: every figure and table of the manuscript from results/.
# Submitted by hpc/run_all.sh. Writes figures/*.pdf and *.png, results/tables/*.tex and hpc/logs/paper_numbers.txt.
#SBATCH --job-name=ctf-paper
source "${CTF_CODE_DIR:?submit through hpc/run_all.sh}/hpc/stage.sh"
cp "$CTF_CODE_DIR/paper.py" "$SCRATCH/code/"
cp "$CTF_CODE_DIR/results/"*.json "$SCRATCH/code/results/"
cd "$SCRATCH/code"
echo "[$(date +%T)] paper.py on $(hostname)"
MPLCONFIGDIR="$SCRATCH/mpl" $PY -u paper.py | tee "$LOG_DIR/paper_numbers.txt"
mkdir -p "$CTF_CODE_DIR/figures" "$CTF_CODE_DIR/results/tables"
cp figures/* "$CTF_CODE_DIR/figures/"
cp results/tables/*.tex "$CTF_CODE_DIR/results/tables/"
echo "[$(date +%T)] done"
