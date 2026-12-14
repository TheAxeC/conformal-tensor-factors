# Sourced by every job of hpc/ after hpc/run_all.sh submitted it with CTF_CODE_DIR set to code/. It reads
# hpc/paths.sh, extracts the packed env on the node (hpc/env_stage.sh), makes the job's scratch folder
# /local/$SLURM_JOB_ID with a copy of the code, and defines stage_inputs, run_module and copy_results.
set -euo pipefail
source "$CTF_CODE_DIR/hpc/paths.sh"
source "$CTF_CODE_DIR/hpc/env_stage.sh"
SR="${SCRATCH_ROOT:-/local}"
SCRATCH="$SR/${SLURM_JOB_ID}"
cleanup() { cd "$HOME"; [ -d "$SCRATCH" ] && rm -rf "$SCRATCH"; }
trap cleanup EXIT SIGINT SIGTERM
mkdir -p "$SCRATCH/cache" "$SCRATCH/code/results"
cp -r "$CTF_CODE_DIR/core" "$CTF_CODE_DIR/experiments" "$SCRATCH/code/"
export TMPDIR="$SCRATCH"
# The paper's runs use each reporting cohort's own draw of calibration cohorts and no per-record output, whatever the
# submitting shell had set; records.slurm sets CTF_RECORDS=1 itself.
export CTF_COHORT_DRAW=own CTF_RECORDS=

# stage_inputs "<source>|<folder under $SCRATCH>" ...: copies each source file or folder into the scratch folder.
# /local is shared by every job on the node and a killed job leaves its scratch behind: under one lock per node, remove
# the scratch of this user's jobs that no longer exist, check the free space against this job's inputs, then copy.
stage_inputs() {
  local e need avail d
  for e in "$@"; do
    [ -e "${e%%|*}" ] || { echo "ERROR: ${e%%|*} missing; bash hpc/run_all.sh --dry-run names how each input is obtained" >&2; exit 1; }
  done
  mkdir -p "$SR/$USER"
  exec 9>"$SR/$USER/.stage.lock"
  flock 9
  if squeue -h -j "$SLURM_JOB_ID" 2>/dev/null | grep -q .; then
    for d in "$SR"/[0-9]*; do
      [ -O "$d" ] && [ "$d" != "$SCRATCH" ] || continue
      squeue -h -j "${d##*/}" 2>/dev/null | grep -q . || rm -rf "$d"
    done
  fi
  need=1
  for e in "$@"; do need=$((need + $(du -sBG "${e%%|*}" | cut -f1 | tr -dc 0-9))); done
  avail=$(df --output=avail -BG "$SR" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge "$need" ] || { echo "ERROR: ${avail}G free on $SR of $(hostname), this job stages ${need}G" >&2; exit 1; }
  for e in "$@"; do mkdir -p "$SCRATCH/${e#*|}"; cp -r "${e%%|*}" "$SCRATCH/${e#*|}/"; done
  flock -u 9
}

# run_module <module> [args]: runs python3 -m <module> in the scratch copy of code/, after marking the start time.
run_module() {
  touch "$SCRATCH/start"
  cd "$SCRATCH/code"
  echo "[$(date +%T)] $* on $(hostname)"
  $PY -u -m "$@"
}

# copy_results: copies every result file the module wrote into code/results/ under its own name, so a rerun replaces
# the committed file of the same name.
copy_results() {
  mkdir -p "$CTF_CODE_DIR/results"
  find "$SCRATCH/code/results" -name "*.json" -newer "$SCRATCH/start" -exec cp {} "$CTF_CODE_DIR/results/" \;
  echo "[$(date +%T)] done"
}
