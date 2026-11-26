"""Replication sets on PTB-XL sub-cohorts: the measurements of core/replication.py on disjoint random cohorts of n
single-record PTB-XL patients, written to results/.

Needs $CTF_CACHE/ptbxl_median_beats.npz (python3 -m experiments.ptbxl_tensor).
Usage: python3 -m experiments.ptbxl_refit <family> <K> <L> <n> <cohorts> [<reporting cohorts> [<anchors> <scaling refits>]]
  (writes results/refit_<family>_K<K>L<L>_n<n>.json; run on the cluster)
  <anchors> (default N_AN) uses the first that many of the N_AN anchor records, and <scaling refits> (default B) sets
  the bootstrap refits behind the scaling and the bootstrap set; every other record and cohort stays the same. A run
  with either set writes refit_<family>_K<K>L<L>_n<n>_an<anchors>_b<scaling refits>.json (the sensitivity grid).
With CTF_RECORDS=1 the file name ends in _records (core/replication.py).
"""

import json
import sys

import numpy as np

from core.data import load_ptbxl, repeat_pairs
from core.paths import RESULTS
from core.replication import N_AN, B, grid_suffix, run


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    family, K, L, n, M = sys.argv[1], *(int(x) for x in sys.argv[2:6])
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    n_an, n_boot = (int(sys.argv[7]), int(sys.argv[8])) if len(sys.argv) > 8 else (N_AN, B)
    d = load_ptbxl()
    first, second, single = repeat_pairs(d)
    res = run(family, K, L, n, M, reps, d["beats"].astype(np.float64), single, first, second, n_an, n_boot)
    path = RESULTS / f"refit_{family}_K{K}L{L}_n{n}{grid_suffix(n_an, n_boot)}.json"
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
