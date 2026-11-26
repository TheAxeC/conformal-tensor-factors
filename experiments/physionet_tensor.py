"""Build the PhysioNet/CinC Challenge 2021 median-beat tensor, one 12-lead x 65-sample beat per record, in the frame
of experiments/ptbxl_tensor.py (core/beats.py): each record is resampled to 100 Hz, high-pass filtered at 0.5 Hz, and the median of the beats in
a -250 ms to +400 ms window around the steepest QRS slope on lead II is kept, in mV.

Sources: chapman_shaoxing, cpsc_2018, cpsc_2018_extra, georgia, ningbo and ptb. The ptb-xl source of the challenge is
PTB-XL itself, which experiments/ptbxl_tensor.py builds with its recording sites; st_petersburg_incart (74 records of 32
subjects) is too small for a cohort. Leads are put in the order I, II, III, aVR, aVL, aVF, V1 to V6.

Inputs:  $PHYSIONET2021_DIR (default ~/data/physionet-challenge-2021) with training/<source>/.../*.hea and *.mat
Output:  $CTF_CACHE/physionet2021_median_beats.npz (default ~/data/conformal-tensor-factors), holding
         beats (N, 12, 65) float32, source (N,) str, record (N,) str, age (N,) float (nan if unknown),
         male (N,) int (-1 if unknown), dx (N,) str (the SNOMED codes, comma separated), n_beats (N,) int.

Usage: python3 -m experiments.physionet_tensor
"""

import sys

import numpy as np
from scipy.signal import resample_poly

from core.beats import FS, WINDOW, highpass, median_beat
from core.paths import CACHE_DIR, PHYSIONET2021_DIR

DIR = PHYSIONET2021_DIR / "training"
SOURCES = ("chapman_shaoxing", "cpsc_2018", "cpsc_2018_extra", "georgia", "ningbo", "ptb")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def header_fields(comments):
    f = {}
    for c in comments:
        if ":" in c:
            k, v = c.split(":", 1)
            f[k.strip()] = v.strip()
    try:
        age = float(f.get("Age", "nan"))
    except ValueError:
        age = np.nan
    male = {"Male": 1, "Female": 0}.get(f.get("Sex", ""), -1)
    return age, male, f.get("Dx", "")


def main():
    import wfdb

    if not DIR.is_dir():
        sys.exit(f"PhysioNet 2021 not found at {DIR}. Download the training set of "
                 "https://physionet.org/content/challenge-2021/1.0.3/ and unpack it there, or set PHYSIONET2021_DIR.")
    paths = [(s, p) for s in SOURCES for p in sorted((DIR / s).rglob("*.hea"))]
    N = len(paths)
    beats = np.zeros((N, 12, sum(WINDOW)), dtype=np.float32)
    n_beats = np.zeros(N, dtype=int)
    age = np.full(N, np.nan)
    male = np.full(N, -1, dtype=int)
    dx = np.empty(N, dtype=object)
    for i, (s, p) in enumerate(paths):
        sig, f = wfdb.rdsamp(str(p.with_suffix("")))
        sig = sig[:, [f["sig_name"].index(name) for name in LEADS]]
        fs = int(round(f["fs"]))
        sig = resample_poly(np.nan_to_num(sig.astype(np.float64)), FS, fs, axis=0)
        mb, n_beats[i] = median_beat(highpass(sig))
        if mb is not None:
            beats[i] = mb
        age[i], male[i], dx[i] = header_fields(f["comments"])
        if (i + 1) % 5000 == 0:
            print(f"{i + 1}/{N} records", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / "physionet2021_median_beats.npz"
    np.savez_compressed(out, beats=beats, source=np.array([s for s, _ in paths]),
                        record=np.array([p.stem for _, p in paths]), age=age, male=male,
                        dx=dx.astype(str), n_beats=n_beats)
    for s in SOURCES:
        m = np.array([q == s for q, _ in paths])
        print(f"{s}: {m.sum()} records, {(n_beats[m] >= 3).sum()} with a median beat")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
