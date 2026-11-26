"""Build the MIMIC-IV-ECG median-beat tensor, one 12-lead x 65-sample beat per record, in the frame of
experiments/ptbxl_tensor.py (core/beats.py): each 500 Hz record is resampled to 100 Hz, high-pass filtered at
0.5 Hz, and the median of the beats in a -250 ms to +400 ms window around the steepest QRS slope on lead II is kept,
in mV. Leads are put in the order I, II, III, aVR, aVL, aVF, V1 to V6 (MIMIC-IV-ECG stores aVF before aVL).

The records are read from the unpacked PhysioNet tree $MIMIC_ECG_DIR/files/ (the wget download of the files/ route)
or, when the zip $MIMIC_ECG_ZIP exists, from the zip without unpacking it: each worker then opens the zip, writes one
record's .hea and .dat to its own temporary folder and reads them with wfdb. Both give the same records.

Inputs:  $MIMIC_ECG_DIR (default ~/data/mimic-ecg) with record_list.csv and either files/ or, at $MIMIC_ECG_ZIP
         (default $MIMIC_ECG_DIR/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip), the zip
Output:  $CTF_CACHE/mimic_median_beats.npz (default ~/data/conformal-tensor-factors), holding
         beats (N, 12, 65) float32, subject_id, study_id, ecg_time (seconds since 1970), n_beats, in the order of
         record_list.csv.

Usage: python3 -m experiments.mimic_tensor [workers]   (an hour on 32 cores; run on the cluster)
"""

import os
import sys
import tempfile
import zipfile
from contextlib import nullcontext
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from core.beats import FS, WINDOW, highpass, median_beat
from core.paths import CACHE_DIR
from core.paths import MIMIC_ECG_DIR as ECG
from core.paths import MIMIC_ECG_ZIP as ZIP

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
CHUNK = 2000


def work(args):
    """Median beats of the records paths[a:b] (paths relative to the zip root folder, or to $MIMIC_ECG_DIR when root
    is None and the records are read from the unpacked tree)."""
    import wfdb

    root, paths = args
    out = np.zeros((len(paths), 12, sum(WINDOW)), dtype=np.float32)
    nb = np.zeros(len(paths), dtype=int)
    failed = []
    with (zipfile.ZipFile(ZIP) if root is not None else nullcontext()) as z, tempfile.TemporaryDirectory() as tmp:
        for i, p in enumerate(paths):
            name = os.path.basename(p)  # the header names its signal file, so the record keeps its own name
            try:
                if root is None:
                    sig, f = wfdb.rdsamp(str(ECG / p))
                else:
                    for ext in (".hea", ".dat"):
                        with open(os.path.join(tmp, name + ext), "wb") as fh:
                            fh.write(z.read(f"{root}{p}{ext}"))
                    sig, f = wfdb.rdsamp(os.path.join(tmp, name))
            except (KeyError, ValueError, OSError) as e:
                failed.append(f"{p}: {type(e).__name__} {e}")
                continue
            finally:
                for ext in (".hea", ".dat"):
                    if os.path.exists(os.path.join(tmp, name + ext)):
                        os.remove(os.path.join(tmp, name + ext))
            sig = sig[:, [f["sig_name"].index(name) for name in LEADS]]
            sig = resample_poly(np.nan_to_num(sig.astype(np.float64)), FS, int(round(f["fs"])), axis=0)
            mb, nb[i] = median_beat(highpass(sig))
            if mb is not None:
                out[i] = mb
    return out, nb, failed


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    if not (ECG / "record_list.csv").exists() or not (ZIP.exists() or (ECG / "files").is_dir()):
        sys.exit(f"MIMIC-IV-ECG not found: need {ECG / 'record_list.csv'} and {ECG / 'files'} (or the zip {ZIP}). "
                 f"Download: wget -r -N -c -np -nH --cut-dirs=3 -P {ECG} https://physionet.org/files/mimic-iv-ecg/1.0/")
    rl = pd.read_csv(ECG / "record_list.csv")
    root = None
    if ZIP.exists():
        with zipfile.ZipFile(ZIP) as z:
            first = next(n for n in z.namelist() if n.endswith(".hea"))
        root = first[:first.index("files/")]
    paths = rl.path.tolist()
    jobs = [(root, paths[a:a + CHUNK]) for a in range(0, len(paths), CHUNK)]
    beats, n_beats, n_failed = [], [], 0
    with Pool(workers) as pool:
        for k, (b, nb, failed) in enumerate(pool.imap(work, jobs)):
            beats.append(b)
            n_beats.append(nb)
            for line in failed[:3]:
                print(f"unreadable record {line}", flush=True)
            n_failed += len(failed)
            if (k + 1) % 20 == 0:
                print(f"{(k + 1) * CHUNK}/{len(paths)} records", flush=True)
    beats, n_beats = np.concatenate(beats), np.concatenate(n_beats)
    t = (pd.to_datetime(rl.ecg_time) - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / "mimic_median_beats.npz"
    np.savez_compressed(out, beats=beats, subject_id=rl.subject_id.to_numpy(), study_id=rl.study_id.to_numpy(),
                        ecg_time=t, n_beats=n_beats)
    print(f"wrote {out}: {len(paths)} records, {n_failed} unreadable, {(n_beats >= 3).sum()} with a median beat")


if __name__ == "__main__":
    main()
