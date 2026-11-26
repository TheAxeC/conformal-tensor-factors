"""Build the PTB-XL median-beat tensor: one 12-lead x 65-sample beat per record (core/beats.py).

Each 100 Hz record is high-pass filtered at 0.5 Hz (baseline wander), QRS complexes are detected on lead II
and aligned on their steepest slope, and the median of the beats in a -250 ms to +400 ms window is kept, so every time
index means the same point of the cardiac cycle in every record. Amplitudes stay in mV; there is no
per-record normalisation, because site and device gain differences are part of what is studied.

Inputs:  $PTBXL_DIR (default ~/data/ptb-xl) with ptbxl_database.csv and records100/
Output:  $CTF_CACHE/ptbxl_median_beats.npz (default ~/data/conformal-tensor-factors), holding
         beats (N, 12, 65) float32, ecg_id, patient_id, site, recording_date (days since 1970), n_beats.

Usage: python3 -m experiments.ptbxl_tensor
"""

import sys

import numpy as np
import pandas as pd

from core.beats import WINDOW, highpass, median_beat
from core.paths import CACHE_DIR, PTBXL_DIR


def main():
    import wfdb

    if not (PTBXL_DIR / "ptbxl_database.csv").exists() or not (PTBXL_DIR / "records100").is_dir():
        sys.exit(f"PTB-XL not found at {PTBXL_DIR}. Download https://physionet.org/content/ptb-xl/1.0.3/ "
                 "and unpack it there (ptbxl_database.csv and records100/ at the top), or set PTBXL_DIR.")
    db = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv")
    beats = np.zeros((len(db), 12, sum(WINDOW)), dtype=np.float32)
    n_beats = np.zeros(len(db), dtype=int)
    for i, fname in enumerate(db.filename_lr):
        sig, _ = wfdb.rdsamp(str(PTBXL_DIR / fname))
        mb, n_beats[i] = median_beat(highpass(np.nan_to_num(sig.astype(np.float64))))
        if mb is not None:
            beats[i] = mb
        if (i + 1) % 2000 == 0:
            print(f"{i + 1}/{len(db)} records", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / "ptbxl_median_beats.npz"
    days = (pd.to_datetime(db.recording_date) - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    np.savez_compressed(out, beats=beats, ecg_id=db.ecg_id.to_numpy(), patient_id=db.patient_id.to_numpy(),
                        site=db.site.fillna(-1).to_numpy(), recording_date=days, n_beats=n_beats)
    print(f"wrote {out}: {len(db)} records, {(n_beats >= 3).sum()} with a median beat")


if __name__ == "__main__":
    main()
