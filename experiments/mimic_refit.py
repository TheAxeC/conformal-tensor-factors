"""Replication sets on MIMIC-IV-ECG sub-cohorts: the measurements of core/replication.py (several sites and one
cohort, every alignment, target 1 - ALPHA = 0.90) on disjoint random cohorts of n patients of one hospital.

Only sinus-rhythm ECGs are used (the machine report names a sinus rhythm and neither atrial fibrillation, flutter nor
pacing, core/data.py), with a median beat of 3 or more beats. A patient with one such ECG is a single-record
patient (cohorts, EV, AN and CA records); a patient with two or more gives the repeat pair of its first two.

Needs $CTF_CACHE/mimic_median_beats.npz (python3 -m experiments.mimic_tensor) and $MIMIC_ECG_DIR/machine_measurements.csv.
Usage: python3 -m experiments.mimic_refit <family> <K> <L> <n> <cohorts> [<reporting cohorts>]
  (writes results/refit_mimic_<family>_K<K>L<L>_n<n>.json, with _shared under CTF_COHORT_DRAW=shared; run on the
  cluster). The draw of calibration and test cohorts is that of core.replication.run.
"""

import json
import sys

import numpy as np

from core.data import load_mimic, sinus_pairs, sinus_studies
from core.paths import RESULTS
from core.replication import N_AN, B, grid_suffix, run


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    family, K, L, n, M = sys.argv[1], *(int(x) for x in sys.argv[2:6])
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    d = load_mimic()
    beats = d["beats"]
    single, first, second = sinus_pairs(d, sinus_studies())
    print(f"{single.size} single-record patients, {first.size} repeat pairs", flush=True)
    idx = np.unique(np.concatenate([single, first, second]))
    pos = np.full(len(beats), -1)
    pos[idx] = np.arange(idx.size)
    X = beats[idx].astype(np.float64)
    res = run(family, K, L, n, M, reps, X, pos[single], pos[first], pos[second])
    res["data"] = "mimic-iv-ecg"
    path = RESULTS / f"refit_mimic_{family}_K{K}L{L}_n{n}{grid_suffix(N_AN, B)}.json"
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
