"""Replication sets across hospitals: does the several-site set of a reporting hospital contain the loading that a
model fitted at another, held-out hospital gives the same patient?

Hospitals. Reporting and test hospitals: chapman_shaoxing, cpsc (cpsc_2018 and cpsc_2018_extra, one collection),
georgia and ningbo of the PhysioNet 2021 training set (experiments/physionet_tensor.py). Calibration-only hospitals: ptb, and the
PTB-XL recording sites with n or more patients (experiments/ptbxl_tensor.py, the first record of each patient). Every hospital
fits its own model (family, K, L) on n of its patients.

For reporting hospital r and test hospital t, the calibration hospitals are the other reporting hospitals and the
calibration-only ones (N_cal of them). Records of r outside its cohort give AN (anchor), CA (calibration) and EV
(evaluation) records. The set for record x is a ball around s_r(x) with radius the quantile at level
(1 - alpha)(1 + 1/N_cal)(1 + 1/N_CA) (core.replication.level) of the pooled residuals d(gamma_{h->r} s_h(c), s_r(c)) over the CA records c and the
calibration hospitals h; coverage is the share of EV records x with d(gamma_{t->r} s_t(x), s_r(x)) inside it. "scaled"
divides every residual by the record's bootstrap refit spread, as in core/replication.py. The one-cohort set of r
(halves scaled, core/replication.py) is tested against hospital t's model as well. Alignments index and anchor, alpha 0.20
and 0.10, REPS independent draws of every cohort.

Needs $CTF_CACHE/physionet2021_median_beats.npz and $CTF_CACHE/ptbxl_median_beats.npz.
Usage: python3 -m experiments.physionet_sites <family> <K> <L> <n>   (writes results/sites_<family>_K<K>L<L>_n<n>.json; cluster)
"""

import json
import sys

import numpy as np

from core.data import load_ptbxl
from core.models import block_scores
from core.paths import CACHE_DIR, RESULTS
from core.replication import Probe, blockwise, joint, level, quantile

REPORTING = ("chapman_shaoxing", "cpsc", "georgia", "ningbo")
ALPHAS = (0.2, 0.1)
ALIGNMENTS = ("index", "anchor")
N_EV, N_AN, N_CA = 600, 400, 300
B, H, REPS = 20, 50, 5


def hospitals(n):
    """{name: beats (N_h, 12, 65)} with at least n records each."""
    path = CACHE_DIR / "physionet2021_median_beats.npz"
    if not path.exists():
        sys.exit(f"{path} not found: run python3 -m experiments.physionet_tensor first.")
    d = np.load(path)
    ok = d["n_beats"] >= 3
    src = np.where(np.char.startswith(d["source"].astype(str), "cpsc_2018"), "cpsc", d["source"].astype(str))
    H_ = {s: d["beats"][ok & (src == s)].astype(np.float64) for s in REPORTING + ("ptb",)}
    p = load_ptbxl()
    order = np.lexsort((p["recording_date"], p["patient_id"]))
    pid = p["patient_id"][order]
    first = order[np.r_[True, pid[1:] != pid[:-1]]]
    for s in np.unique(p["site"][first]):
        rows = first[p["site"][first] == s]
        if s >= 0 and rows.size >= n:
            H_[f"ptbxl_site{int(s)}"] = p["beats"][rows].astype(np.float64)
    return {k: v for k, v in H_.items() if len(v) >= n}


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    family, K, L, n = sys.argv[1], *(int(x) for x in sys.argv[2:5])
    rng = np.random.default_rng(0)
    pr = Probe(family, K, L, rng)
    Hs = hospitals(n)
    names = list(Hs)
    print({k: len(v) for k, v in Hs.items()}, flush=True)
    out = {}

    def add(key, value):
        out.setdefault(key, []).append(float(value))

    for rep in range(REPS):
        draws = {h: rng.permutation(len(Hs[h])) for h in names}
        models = {h: pr.fit(Hs[h][draws[h][:n]]) for h in names}
        for r in REPORTING:
            rest = draws[r][n:]
            sets = dict(an=Hs[r][rest[:N_AN]], ca=Hs[r][rest[N_AN:N_AN + N_CA]],
                        ev=Hs[r][rest[N_AN + N_CA:N_AN + N_CA + N_EV]])
            S = {h: pr.scores(models[h], sets) for h in names}
            mr, sr = models[r], S[r]
            Xr = Hs[r][draws[r][:n]]
            u = np.sqrt((np.linalg.norm(block_scores(family, mr, Xr), axis=2) ** 2).mean(0)) + 1e-12
            norm = np.sqrt((joint(sr["ev"], 0 * sr["ev"], u) ** 2).mean())
            size = np.linalg.norm(sr["ev"], axis=2) / u[None]
            boots = []
            for _ in range(B):
                mb = pr.fit(Xr[rng.choice(n, n)])
                boots.append((mb, pr.scores(mb, sets)))
            halves = []
            for _ in range(H):
                perm = rng.permutation(n)
                pair = []
                for half in (perm[:n // 2], perm[n // 2:2 * (n // 2)]):
                    mh = pr.fit(Xr[half])
                    pair.append((mh, pr.scores(mh, sets)))
                halves.append(pair)
            for how in ALIGNMENTS:
                g = {h: pr.gamma(models[h], S[h], mr, sr, how) for h in names if h != r}
                Rj = {h: joint(g[h](S[h]["ca"]), sr["ca"], u) for h in g}
                Rb = {h: blockwise(g[h](S[h]["ca"]), sr["ca"], u) for h in g}
                Tj = {h: joint(g[h](S[h]["ev"]), sr["ev"], u) for h in g}
                Tb = {h: blockwise(g[h](S[h]["ev"]), sr["ev"], u) for h in g}
                gb = [(pr.gamma(mb, sb, mr, sr, how), sb) for mb, sb in boots]
                sig = {k: np.median(np.stack([joint(f(sb[k]), sr[k], u) for f, sb in gb]), 0) + 1e-9 for k in ("ca", "ev")}
                bsig = {k: np.median(np.stack([blockwise(f(sb[k]), sr[k], u) for f, sb in gb]), 0) + 1e-9 for k in ("ca", "ev")}
                hj, hb = [], []
                for (ma, sa), (mb2, sb2) in halves:
                    fa, fb = pr.gamma(ma, sa, mr, sr, how), pr.gamma(mb2, sb2, mr, sr, how)
                    hj.append(joint(fa(sa["ca"]), fb(sb2["ca"]), u) / sig["ca"])
                    hb.append(blockwise(fa(sa["ca"]), fb(sb2["ca"]), u) / bsig["ca"])
                hj, hb = np.concatenate(hj), np.concatenate(hb)
                for t in REPORTING:
                    if t == r:
                        continue
                    cal = [h for h in names if h not in (r, t)]
                    for alpha in ALPHAS:
                        lev = level(alpha, len(cal), len(sets["ca"]))
                        pj = np.concatenate([Rj[h] for h in cal])
                        pb = np.concatenate([Rb[h] for h in cal])
                        sc, bsc = np.tile(sig["ca"], len(cal)), np.tile(bsig["ca"], (len(cal), 1))
                        arms = {
                            "sites": (quantile(pj, lev), np.array([quantile(pb[:, k], lev) for k in range(K)])[None], 1, 1),
                            "sites scaled": (quantile(pj / sc, lev), np.array([quantile(pb[:, k] / bsc[:, k], lev) for k in range(K)])[None],
                                             sig["ev"], bsig["ev"]),
                        }
                        if how == "anchor":
                            hl = level(alpha, H, len(sets["ca"]))
                            arms["halves scaled"] = (quantile(hj, hl), np.array([quantile(hb[:, k], hl) for k in range(K)])[None],
                                                     sig["ev"], bsig["ev"])
                        for arm, (q, qb, s1, sb1) in arms.items():
                            rad, brad = q * s1 * np.ones(N_EV), qb * sb1 * np.ones((N_EV, K))
                            key = f"{arm} {how} alpha {alpha}"
                            for k2, v in ((f"{key}: coverage", np.mean(Tj[t] <= rad)),
                                          (f"{key}: block coverage min", min(np.mean(Tb[t][:, k] <= brad[:, k]) for k in range(K))),
                                          (f"{key}: radius over norm", np.median(rad) / norm),
                                          (f"{key}: share excluding zero", np.mean(size > brad)),
                                          (f"{key} {r} to {t}: coverage", np.mean(Tj[t] <= rad))):
                                add(k2, v)
            print(f"draw {rep} reporting {r} done", flush=True)
    res = dict(family=family, K=K, L=L, n=n, hospitals={k: len(v) for k, v in Hs.items()},
               calibration_hospitals=len(Hs) - 2, reps=REPS,
               results={k: dict(mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v)), 4)) for k, v in out.items()})
    path = RESULTS / f"sites_{family}_K{K}L{L}_n{n}.json"
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "results"}, indent=1))


if __name__ == "__main__":
    main()
