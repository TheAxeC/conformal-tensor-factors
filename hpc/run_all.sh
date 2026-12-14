#!/bin/bash
# Rebuild every result of the paper from the raw inputs on a SLURM cluster, then every figure and table.
#   bash hpc/run_all.sh             check the prerequisites, then submit the whole dependency graph
#   bash hpc/run_all.sh --dry-run   check the prerequisites and print every sbatch line; submits nothing
#   bash hpc/run_all.sh --only <job>  submit one job of the graph alone, with no dependency (e.g. --only sites)
# Run it on the cluster login node from any folder; it only checks files and calls sbatch. The graph: the three
# median-beat caches from the raw data, the PTB-XL and MIMIC-IV-ECG refit settings, the sensitivity grid, the
# per-record run and the hospital runs, each waiting on the caches it reads, and a final job that runs paper.py once
# every result job has finished. Every path and the resources are in hpc/paths.sh; the partition, the QOS, the
# node-local disk and the Python are in hpc/cluster.sh (code/README.md, "Running on another cluster").
set -euo pipefail
DRY=0
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --only) ONLY="${2:?--only needs a job name}"; shift ;;
    *) echo "usage: bash hpc/run_all.sh [--dry-run] [--only <job>]" >&2; exit 2 ;;
  esac
  shift
done
CTF_CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export CTF_CODE_DIR
source "$CTF_CODE_DIR/hpc/paths.sh"
source "$CTF_CODE_DIR/hpc/cluster.sh"

# Prerequisites: the raw inputs that cannot be shipped and the packed env. Each missing one is named with the
# commands that obtain or build it.
missing=0
need() {  # need <path> <what> <fix lines...>
  local path=$1 what=$2
  shift 2
  if [ -e "$path" ]; then
    echo "  ok       $what: $path"
  else
    echo "  MISSING  $what: $path"
    local line
    for line in "$@"; do echo "             $line"; done
    missing=1
  fi
}
echo "Prerequisites (paths from hpc/paths.sh):"
PTBXL_FIX=("PTB-XL 1.0.3 is open access (https://physionet.org/content/ptb-xl/1.0.3/):"
  "wget -r -N -c -np -nH --cut-dirs=3 -P \"$PTBXL_DIR\" https://physionet.org/files/ptb-xl/1.0.3/")
need "$PTBXL_DIR/ptbxl_database.csv" "PTB-XL 1.0.3 database" "${PTBXL_FIX[@]}"
need "$PTBXL_DIR/records100" "PTB-XL 1.0.3 100 Hz records" "${PTBXL_FIX[@]}"
need "$PTBXL_DIR/ptbxl_v103_changelog.txt" "PTB-XL version 1.0.3 (its changelog)" "${PTBXL_FIX[@]}"
for s in chapman_shaoxing cpsc_2018 cpsc_2018_extra georgia ningbo ptb; do
  need "$PHYSIONET2021_DIR/training/$s" "PhysioNet 2021 training source $s" \
    "The PhysioNet/CinC Challenge 2021 data 1.0.3 is open access (https://physionet.org/content/challenge-2021/1.0.3/):" \
    "wget -r -N -c -np -nH --cut-dirs=3 -P \"$PHYSIONET2021_DIR\" https://physionet.org/files/challenge-2021/1.0.3/training/$s/"
done
MIMIC_FIX=("MIMIC-IV-ECG 1.0 is open access under the ODbL (https://physionet.org/content/mimic-iv-ecg/1.0/):"
  "wget -r -N -c -np -nH --cut-dirs=3 -P \"$MIMIC_ECG_DIR\" https://physionet.org/files/mimic-iv-ecg/1.0/")
need "$MIMIC_ECG_DIR/record_list.csv" "MIMIC-IV-ECG record list" "${MIMIC_FIX[@]}"
need "$MIMIC_ECG_DIR/machine_measurements.csv" "MIMIC-IV-ECG machine measurements" "${MIMIC_FIX[@]}"
if [ -f "$MIMIC_ECG_ZIP" ]; then
  echo "  ok       MIMIC-IV-ECG records, as the zip: $MIMIC_ECG_ZIP"
else
  need "$MIMIC_ECG_DIR/files" "MIMIC-IV-ECG records (the files/ tree, or the zip at MIMIC_ECG_ZIP)" "${MIMIC_FIX[@]}"
fi
need "$ENV_TARBALL" "packed Python env" "Build it once on the cluster login node, from code/: bash -l hpc/env_build.sh"
if [ "$missing" = 1 ]; then
  if [ "$DRY" = 1 ]; then
    echo "Some prerequisites are missing (above); a real run stops here. The graph it would submit:"
  else
    echo "ERROR: obtain the missing prerequisites above; nothing was submitted." >&2
    exit 1
  fi
fi
if [ "$DRY" = 0 ]; then
  command -v sbatch > /dev/null || { echo "ERROR: sbatch not found; run this on the cluster login node." >&2; exit 1; }
  cluster_check cpu python
  mkdir -p "$LOG_DIR"
fi

# submit <job> <array size or 0> <array throttle or ""> <jobs it waits on...>: one sbatch line for hpc/<job>.slurm with
# the resources RES_<job> of hpc/paths.sh; the job id is kept in JOB_<job> for the jobs that wait on it.
submit() {
  local name=$1 size=$2 throttle=$3
  shift 3
  local res_var="RES_$name" deps="" dep id_var array="" out="%x_%j.out"
  if [ -z "$ONLY" ]; then
    for dep in "$@"; do
      id_var="JOB_$dep"
      deps="$deps:${!id_var}"
    done
  fi
  if [ "$size" -gt 0 ]; then
    array="--array=0-$((size - 1))$throttle"
    out="%x_%A_%a.out"
  fi
  local cmd=(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"})
  # shellcheck disable=SC2206
  cmd+=(${!res_var} "--job-name=ctf-${name//_/-}" "--output=$LOG_DIR/$out" "--export=ALL,CTF_CODE_DIR=$CTF_CODE_DIR")
  [ -n "$array" ] && cmd+=("$array")
  [ -n "$deps" ] && cmd+=("--dependency=afterok$deps")
  cmd+=("$CTF_CODE_DIR/hpc/$name.slurm")
  if [ "$DRY" = 1 ]; then
    echo "${cmd[*]}"
    printf -v "JOB_$name" '%s' "<$name>"
  else
    local id
    id=$("${cmd[@]}")
    id=${id%%;*}
    printf -v "JOB_$name" '%s' "$id"
    echo "submitted $name as job $id${deps:+ (after$deps)}"
  fi
}

N_REFIT=${#REFIT_SETTINGS[@]}
N_GRID=${#GRID_SETTINGS[@]}
N_SITES=${#SITES_SETTINGS[@]}
graph() {  # every job of the graph, in dependency order
  case "${ONLY:-all}" in all|cache_ptbxl) submit cache_ptbxl 0 "" ;; esac
  case "${ONLY:-all}" in all|cache_physionet) submit cache_physionet 0 "" ;; esac
  case "${ONLY:-all}" in all|cache_mimic) submit cache_mimic 0 "" ;; esac
  case "${ONLY:-all}" in all|refit_ptbxl) submit refit_ptbxl "$N_REFIT" "" cache_ptbxl ;; esac
  case "${ONLY:-all}" in all|refit_mimic) submit refit_mimic "$N_REFIT" "%$MIMIC_LANES" cache_mimic ;; esac
  case "${ONLY:-all}" in all|grid) submit grid "$N_GRID" "" cache_ptbxl ;; esac
  case "${ONLY:-all}" in all|records) submit records 0 "" cache_ptbxl ;; esac
  case "${ONLY:-all}" in all|sites) submit sites "$N_SITES" "" cache_ptbxl cache_physionet ;; esac
  case "${ONLY:-all}" in all|paper) submit paper 0 "" refit_ptbxl refit_mimic grid records sites ;; esac
}
case "${ONLY:-all}" in
  all|cache_ptbxl|cache_physionet|cache_mimic|refit_ptbxl|refit_mimic|grid|records|sites|paper) ;;
  *) echo "ERROR: unknown job $ONLY" >&2; exit 2 ;;
esac
echo "Jobs (${N_REFIT} refit settings per collection, ${N_GRID} grid cells, ${N_SITES} hospital settings):"
graph
if [ "$DRY" = 0 ]; then
  echo "Logs in $LOG_DIR. When the paper job has finished: figures/, results/tables/ and $LOG_DIR/paper_numbers.txt."
fi
