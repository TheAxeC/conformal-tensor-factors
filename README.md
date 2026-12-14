# conformal-tensor-factors: code

This folder holds the code of the paper "Gauge-Aware Conformal Prediction for Block-Term Tensor Factors". It builds 12-lead median-beat tensors from three public electrocardiogram collections, fits block-term models to many small cohorts, computes replication sets for each record's block loadings, and rebuilds every figure, table and result number of the paper. The headline: on PTB-XL and MIMIC-IV-ECG sub-cohorts at alpha = 0.10, the several-site set under anchor alignment covers another cohort's refit loading at 0.921 to 0.970 over 16 settings, and its block sets exclude zero for 0.04 to 0.55 of record-blocks, against at most 0.003 when blocks are paired by index.

## What it computes

A block-term model writes each record (a 12-lead by 65-sample median beat) as a sum of K blocks, each with a loading for that record: a scalar in the rank-(L,L,1) family ("ll1", `core/btd.py`) and an L x L core in the per-record-core family ("core", `core/coreblocks.py`). Two models fitted on independent cohorts never share a frame: their blocks can come in another order, with another sign and, for a core, another rotation inside the block. A replication set for a record is a set around the reporting cohort's loading that contains, with a stated probability, the loading that an independent cohort's refit of the same model gives the same record.

- Alignments (`core/gauge.py`, `core/replication.py`). Index pairing takes the blocks as they come. Template alignment matches each partner model's blocks to the reporting model's blocks by the blocks themselves. Anchor alignment matches them, with sign and rotation, by the loadings both models give a shared set of anchor records.
- The several-site set (`core/replication.py`). Partner cohorts each fit their own model and score shared calibration records; the radius is the quantile at level (1 - alpha)(1 + 1/N)(1 + 1/C) of the pooled residuals between each aligned partner loading and the reporting loading, over N calibration cohorts and C calibration records. The scaled set divides each residual by the record's spread over 20 bootstrap refits of the reporting cohort.
- The one-cohort set (`core/replication.py`). With no partner cohorts, the partners are replaced by 50 half/half splits of the reporting cohort, at level 0.921, with a quarter-to-half check of how the quantile changes with the fitted size.
- The comparison procedure is the aligned bootstrap of one cohort at B = 500, and the next-visit set covers the loading of a patient's next record, calibrated on 1,000 repeat pairs.
- The runs measure coverage of the replication target, the radius over the root-mean-square loading norm, and the share of record-blocks whose block set excludes zero, on PTB-XL and MIMIC-IV-ECG sub-cohorts (16 settings) and across PhysioNet 2021 hospitals (5 settings).

## Requirements

Python 3.10 or later with numpy 1.24 or later (below 3), scipy 1.10 or later, pandas 2.0 or later, wfdb 4.1 or later and matplotlib 3.7 or later, as `requirements.txt` pins them: `pip install -r requirements.txt`. The result runs need a SLURM cluster with a CPU partition and node-local scratch (`SCRATCH_ROOT`, default `/local`); `hpc/env_build.sh` builds the packed Python environment the jobs use, which carries its own CPython 3.12.3 (`hpc/python.sh`) and the exact packages of the reported runs (`hpc/requirements-lock.txt`: numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, wfdb 4.3.1, matplotlib 3.11.2). `paper.py` runs on a laptop in a few seconds.

## Data

Three raw inputs, none shipped here. Every path is set in `hpc/paths.sh`, each from an environment variable with a default under `$HOME/data`.

- PTB-XL 1.0.3 (open access, https://physionet.org/content/ptb-xl/1.0.3/), read from `$PTBXL_DIR` (default `~/data/ptb-xl`): `ptbxl_database.csv` and `records100/`.
- PhysioNet/Computing in Cardiology Challenge 2021 data 1.0.3 (open access, https://physionet.org/content/challenge-2021/1.0.3/), read from `$PHYSIONET2021_DIR/training` (default `~/data/physionet-challenge-2021/training`): the sources `chapman_shaoxing`, `cpsc_2018`, `cpsc_2018_extra`, `georgia`, `ningbo` and `ptb`.
- MIMIC-IV-ECG 1.0 (open access under the Open Database License, https://physionet.org/content/mimic-iv-ecg/1.0/), read from `$MIMIC_ECG_DIR` (default `~/data/mimic-ecg`): `record_list.csv`, `machine_measurements.csv` and the records under `files/`, downloaded with `wget -r -N -c -np -nH --cut-dirs=3 -P ~/data/mimic-ecg https://physionet.org/files/mimic-iv-ecg/1.0/`. When the project's zip is present at `$MIMIC_ECG_ZIP`, the records are read from the zip instead.

`bash run_all.sh --dry-run` checks each input and prints the exact download command for any that is missing. The pipeline builds three median-beat caches from these inputs into `$CTF_CACHE` (default `~/data/conformal-tensor-factors`): `ptbxl_median_beats.npz`, `physionet2021_median_beats.npz` and `mimic_median_beats.npz`.

## Run

On the cluster login node, once: `bash -l hpc/env_build.sh` (puts CPython 3.12.3 into a venv on the login node's `/tmp`, installs `hpc/requirements-lock.txt` into it and packs it to `$ENV_TARBALL`; it computes nothing). Then the one documented command:

    bash run_all.sh             # check every prerequisite, then submit the whole SLURM dependency graph
    bash run_all.sh --dry-run   # check the prerequisites and print every sbatch line with its dependency; submits nothing

`run_all.sh` calls `hpc/run_all.sh`, which stops at the top with the fix for any missing input or the missing environment. It then submits, in dependency order: the three cache builds; the 8 PTB-XL and 8 MIMIC-IV-ECG refit settings as two array jobs, each after its cache; the 16 cells of the sensitivity grid; the per-record run; the 5 hospital settings; and a final job that runs `paper.py` once every result job has finished. Each job stages its inputs to `/local/$SLURM_JOB_ID`, runs there and copies its result back to `results/` under the name of the committed file. Job logs go to `hpc/logs/`, and the numbers `paper.py` prints to `hpc/logs/paper_numbers.txt`. `bash hpc/run_all.sh --only <job>` submits one job of the graph alone (for example `--only sites`). The longest job, the PTB-XL refit of core K = 4, L = 4 at n = 500, took 27 h 45 min on 8 CPU cores; the MIMIC-IV-ECG refits took up to 14 h 35 min, a grid cell up to 1 h 32 min and a hospital setting up to 2 h 56 min. The wall time of each job in `hpc/paths.sh` is about twice its longest measured time.

The result files ship in `results/`, so `python3 paper.py` rebuilds every figure and table of the paper from them with no data and no cluster; `run_all.sh` regenerates those result files from the raw inputs.

    python3 paper.py

It writes `figures/*.pdf` and `figures/*.png`, writes each table's tabular to `results/tables/<name>.tex`, and prints every result number of the text, section by section.

## Running on another cluster

`run_all.sh` reads its cluster settings from environment variables, each with the University of Twente value as its default (`hpc/cluster.sh`), and stops before it submits anything when one of them does not exist on the cluster it runs on:

| Variable | Default | What it sets |
| --- | --- | --- |
| `CPU_PARTITION` | `main-cpu` | partition of the jobs that use no GPU; empty: the `--partition` line of each job script |
| `SLURM_QOS` | empty | quality of service of every job; empty: the cluster default |
| `SCRATCH_ROOT` | `/local` | node-local disk the jobs stage the environment and work on |
| `ENV_PYTHON` | `/usr/bin/python3` | the Python that builds the packed environment and runs it on the nodes |

For example: `CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash run_all.sh`. `ENV_PYTHON` must be the same minor version on the login node, where the environment is built, and on the compute nodes; a job stops on a node where it is not. The pipeline has no GPU job, so the GPU variables are unused.


## What each result comes from

| Job (hpc/) or output | Settings | Writes | Used in |
|---|---|---|---|
| `cache_ptbxl.slurm` | PTB-XL records | `$CTF_CACHE/ptbxl_median_beats.npz` | every PTB-XL result |
| `cache_physionet.slurm` | six challenge sources | `$CTF_CACHE/physionet2021_median_beats.npz` | hospital runs |
| `cache_mimic.slurm` | MIMIC-IV-ECG records | `$CTF_CACHE/mimic_median_beats.npz` | every MIMIC-IV-ECG result |
| `refit_ptbxl.slurm` (array of 8) | `REFIT_SETTINGS` | `results/refit_<family>_K<K>L<L>_n<n>.json` | Tables 2, 3 and 5, Figures 1 and 2, Sections 3 to 6 |
| `refit_mimic.slurm` (array of 8) | `REFIT_SETTINGS` | `results/refit_mimic_<family>_K<K>L<L>_n<n>.json` | Tables 2, 3 and 5, Figures 1 and 2, Sections 3 to 6 |
| `grid.slurm` (array of 16) | `GRID_SETTINGS` | `results/refit_<family>_K<K>L<L>_n150_an<anchors>_b<refits>.json` | Figure 4, Sections 5.3.1 and 5.4 |
| `records.slurm` | `RECORDS_SETTING` | `results/refit_core_K2L2_n150_records.json` | Figures 3 and E1, Section 5.3, Appendix E |
| `sites.slurm` (array of 5) | `SITES_SETTINGS` | `results/sites_<family>_K<K>L<L>_n<n>.json` | Tables 4 and 6, Section 5.5 |
| `paper.py` | all of `results/` | `results/tables/level.tex` | Table 1 (the quantile level) |
| `paper.py` | | `results/tables/main.tex` | Table 2 (the main results) |
| `paper.py` | | `results/tables/one_cohort.tex` | Table 3 (one-cohort set and aligned bootstrap) |
| `paper.py` | | `results/tables/hospitals.tex` | Table 4 (across hospitals) |
| `paper.py` | | `results/tables/template.tex` | Table 5 (template alignment, Appendix C) |
| `paper.py` | | `results/tables/hospital_pairs.tex` | Table 6 (every hospital pair, Appendix D) |
| `paper.py` | | `results/tables/supplement.tex` | Table 7 (unscaled sets, bootstrap share and quarter-to-half ratio, Appendix F) |
| `paper.py` | | `figures/fig1_coverage_per_cohort` | Figure 1 |
| `paper.py` | | `figures/fig2_width_separation` | Figure 2 |
| `paper.py` | | `figures/fig3_sensitivity_grid` | Figure 4 |
| `paper.py` | | `figures/fig4_record_separation` | Figure 3 |
| `paper.py` | | `figures/figE1_single_records` | Figure E1 |

Every printed number follows one rounding rule: a mean is computed exactly from the decimals stored in the result files (over the per-cohort values of a refit file, over the pair values of a hospital file, and from the stored summary only for the hospital radius and shares, which the files hold only as a summary), then rounded half up to the digits shown, so a tie such as 0.9245 gives 0.925. A standard error, a ratio or a level is rounded half up from its value in double precision.

The settings are `<family> <K> <L> <n>`: ll1 with K = 4, L = 1 at n = 50, 150 and 500; core with K = 2, L = 2 at n = 50, 150 and 500; core with K = 4, L = 2 at n = 150; core with K = 4, L = 4 at n = 500. The grid crosses 100, 200 and 400 anchor records with 10, 20 and 50 scaling refits for ll1 K = 4, L = 1 and core K = 2, L = 2 at n = 150; its cell at 400 anchors and 20 refits is the main run. The hospital settings are ll1 K = 4, L = 1 at n = 50 and 150, core K = 2, L = 2 at n = 50 and 150, and core K = 4, L = 2 at n = 150.

## Layout

    run_all.sh              the one documented command (calls hpc/run_all.sh)
    paper.py                every figure, table and result number of the paper from results/
    requirements.txt        the packages the code imports, for a local install
    core/btd.py             rank-(L,L,1) block-term decomposition (ll1), ridge-regularised alternating least squares
    core/coreblocks.py      block model with an L x L core per record and block (core), and the Procrustes rotation of two fits
    core/gauge.py           block matching: index, template (weight cosine, subspace angles)
    core/replication.py     the replication sets: alignments, several-site set, one-cohort set, aligned bootstrap, next-visit set, the level
    core/models.py          fitting a family, block scores, held-out error
    core/data.py            loading the caches, repeat pairs, the MIMIC-IV-ECG sinus-rhythm records
    core/beats.py           median beats: high-pass filter, R-peak detection, beat window
    core/paths.py           result, figure and data paths
    experiments/ptbxl_tensor.py      PTB-XL median-beat cache
    experiments/physionet_tensor.py  PhysioNet 2021 median-beat cache
    experiments/mimic_tensor.py      MIMIC-IV-ECG median-beat cache, read from files/ or the zip
    experiments/ptbxl_refit.py       replication sets on PTB-XL sub-cohorts (main runs, grid, per-record run)
    experiments/mimic_refit.py       replication sets on MIMIC-IV-ECG sinus-rhythm sub-cohorts
    experiments/physionet_sites.py   replication sets across PhysioNet 2021 hospitals
    hpc/paths.sh            every path, the resources of each job and the settings of each array job
    hpc/cluster.sh          the partition, the QOS, the node-local disk and the Python ("Running on another cluster")
    hpc/run_all.sh          prerequisite checks and the SLURM dependency graph
    hpc/stage.sh            sourced by every job: env, scratch folder, input staging, result copy
    hpc/env_build.sh        builds the packed Python environment on the login node
    hpc/python.sh           the CPython build the environment carries, by version, URL and SHA-256
    hpc/requirements-lock.txt  the exact packages of the environment of the reported runs
    hpc/env_stage.sh        extracts it on each compute node
    hpc/*.slurm             one job per cache, per run family and for paper.py
    results/                the result files of the runs, and results/tables/
    figures/                the figures paper.py writes

Every module runs from this folder as `python3 -m experiments.<name>`; each runner's docstring gives its arguments.

## License and citation

MIT License, see `LICENSE`. When you use this code, cite the paper: Axel Faes and Maryam Amir Haeri, "Gauge-Aware Conformal Prediction for Block-Term Tensor Factors".
