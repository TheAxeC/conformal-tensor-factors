# The one editable place of the cluster pipeline: every data path, the partition, the resources of each job and the
# settings each array job runs. hpc/run_all.sh and every job of hpc/ source this file; nothing else holds a path.
# Each path can also be set in the environment before running hpc/run_all.sh.

# Raw inputs. Each data root defaults to a folder under $DATA_ROOT.
DATA_ROOT="${DATA_ROOT:-$HOME/data}"
PTBXL_DIR="${PTBXL_DIR:-$DATA_ROOT/ptb-xl}"                                # PTB-XL 1.0.3, unpacked
PHYSIONET2021_DIR="${PHYSIONET2021_DIR:-$DATA_ROOT/physionet-challenge-2021}"  # holds training/<source>/
MIMIC_ECG_DIR="${MIMIC_ECG_DIR:-$DATA_ROOT/mimic-ecg}"                     # record_list.csv, machine_measurements.csv, files/
MIMIC_ECG_ZIP="${MIMIC_ECG_ZIP:-$MIMIC_ECG_DIR/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip}"  # used instead of files/ when present

# Intermediates: the three median-beat caches the cache jobs write and the other jobs read.
CTF_CACHE="${CTF_CACHE:-$DATA_ROOT/conformal-tensor-factors}"

# The packed Python env (hpc/env_build.sh writes it, hpc/env_stage.sh extracts it on each node).
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/conformal-tensor-factors_env.tgz}"

# Job logs.
LOG_DIR="${LOG_DIR:-$CTF_CODE_DIR/hpc/logs}"

# Partition and a node to leave out (empty for none).
PARTITION="${PARTITION:-main-cpu}"
EXCLUDE="${EXCLUDE:-ctit088}"

# Resources per job: sbatch options for CPUs, memory and wall time. Each wall time of a result job is about twice the
# longest elapsed time measured for a job of its kind, and never below 1 h; the cache jobs have no measured time.
RES_cache_ptbxl="--cpus-per-task=4 --mem=16G --time=04:00:00"
RES_cache_physionet="--cpus-per-task=4 --mem=16G --time=12:00:00"
RES_cache_mimic="--cpus-per-task=32 --mem=64G --time=12:00:00"
RES_refit_ptbxl="--cpus-per-task=8 --mem=32G --time=2-08:00:00"
RES_refit_mimic="--cpus-per-task=8 --mem=48G --time=1-06:00:00"
RES_grid="--cpus-per-task=8 --mem=32G --time=03:15:00"
RES_records="--cpus-per-task=8 --mem=32G --time=01:00:00"
RES_sites="--cpus-per-task=4 --mem=24G --time=02:30:00"
RES_paper="--cpus-per-task=1 --mem=4G --time=01:00:00"

# At most this many MIMIC-IV-ECG refit tasks run at once, so few jobs stage the 2.3 GB cache onto one node together.
MIMIC_LANES=3

# Settings, one per array index: <family> <K> <L> <n> <cohorts> [<reporting cohorts> [<anchors> <scaling refits>]],
# the arguments of experiments.ptbxl_refit and experiments.mimic_refit.
REFIT_SETTINGS=(
  "ll1 4 1 50 60"
  "ll1 4 1 150 60"
  "ll1 4 1 500 30"
  "core 2 2 50 60"
  "core 2 2 150 60"
  "core 2 2 500 30"
  "core 4 2 150 60"
  "core 4 4 500 30"
)
# The sensitivity grid on PTB-XL: anchors 100, 200, 400 by scaling refits 10, 20, 50 for two settings at n = 150. The
# cell with 400 anchors and 20 refits is the main run of REFIT_SETTINGS and is not repeated.
GRID_SETTINGS=()
for s in "ll1 4 1" "core 2 2"; do
  for an in 100 200 400; do
    for b in 10 20 50; do
      [ "$an" = 400 ] && [ "$b" = 20 ] && continue
      GRID_SETTINGS+=("$s 150 60 8 $an $b")
    done
  done
done
# The per-record run (CTF_RECORDS=1): the first reporting cohort of PTB-XL core K=2 L=2 n=150.
RECORDS_SETTING="core 2 2 150 60 1"
# The hospital runs: <family> <K> <L> <n>, the arguments of experiments.physionet_sites.
SITES_SETTINGS=(
  "ll1 4 1 50"
  "ll1 4 1 150"
  "core 2 2 50"
  "core 2 2 150"
  "core 4 2 150"
)
