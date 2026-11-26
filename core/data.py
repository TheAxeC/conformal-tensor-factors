"""Loading the median-beat caches and choosing the records of the experiments.

PTB-XL: the cache of experiments/ptbxl_tensor.py; a record counts when its median beat has 3 or more beats.
MIMIC-IV-ECG: the cache of experiments/mimic_tensor.py, restricted to sinus-rhythm ECGs (the machine report names a
sinus rhythm and neither atrial fibrillation, flutter nor pacing) with a median beat of 3 or more beats.
"""

import sys

import numpy as np
import pandas as pd

from core.paths import CACHE_DIR, MIMIC_ECG_DIR


def load_ptbxl():
    """The PTB-XL cache, restricted to the records with a median beat."""
    path = CACHE_DIR / "ptbxl_median_beats.npz"
    if not path.exists():
        sys.exit(f"{path} not found: run python3 -m experiments.ptbxl_tensor first.")
    d = np.load(path)
    valid = d["n_beats"] >= 3
    return {k: d[k][valid] for k in d.files}


def repeat_pairs(d):
    """Index pairs (first, second) of the first two records of every patient with two or more, and the indices of
    the single-record patients' records."""
    order = np.lexsort((d["recording_date"], d["patient_id"]))
    pid = d["patient_id"][order]
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    counts = np.diff(np.r_[starts, pid.size])
    rep = starts[counts >= 2]
    single = order[starts[counts == 1]]
    return order[rep], order[rep + 1], single


def load_mimic():
    """The MIMIC-IV-ECG cache."""
    path = CACHE_DIR / "mimic_median_beats.npz"
    if not path.exists():
        sys.exit(f"{path} not found: run python3 -m experiments.mimic_tensor first (hpc/cache_mimic.slurm).")
    return dict(np.load(path))


def sinus_studies():
    """The study ids whose machine report names a sinus rhythm and neither AF, flutter nor pacing."""
    cols = ["study_id"] + [f"report_{i}" for i in range(18)]
    m = pd.read_csv(MIMIC_ECG_DIR / "machine_measurements.csv", usecols=cols, low_memory=False)
    text = m[[f"report_{i}" for i in range(18)]].fillna("").agg(" ".join, axis=1).str.lower()
    return m.study_id[text.str.contains("sinus")
                      & ~text.str.contains("atrial fib|atrial flut|afib|paced|pacing|pacemaker")].to_numpy()


def sinus_pairs(d, sinus):
    """(single, first, second): cache indices of the single-record patients and of the repeat pairs, over the
    sinus-rhythm records with a median beat of 3 or more beats."""
    keep = np.flatnonzero(np.isin(d["study_id"], sinus) & (d["n_beats"] >= 3))
    sid, t = d["subject_id"][keep], d["ecg_time"][keep]
    order = keep[np.lexsort((t, sid))]
    pid = d["subject_id"][order]
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    counts = np.diff(np.r_[starts, pid.size])
    rep = starts[counts >= 2]
    return order[starts[counts == 1]], order[rep], order[rep + 1]
