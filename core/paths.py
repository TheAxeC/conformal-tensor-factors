"""Where the code reads its inputs and writes its outputs.

Each data root comes from an environment variable with a default under ~/data; hpc/paths.sh sets the same variables
for the cluster jobs. Results go to results/ and figures to figures/, both inside code/.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = RESULTS / "tables"

CACHE_DIR = Path(os.environ.get("CTF_CACHE", "~/data/conformal-tensor-factors")).expanduser()
PTBXL_DIR = Path(os.environ.get("PTBXL_DIR", "~/data/ptb-xl")).expanduser()
PHYSIONET2021_DIR = Path(os.environ.get("PHYSIONET2021_DIR", "~/data/physionet-challenge-2021")).expanduser()
MIMIC_ECG_DIR = Path(os.environ.get("MIMIC_ECG_DIR", "~/data/mimic-ecg")).expanduser()
MIMIC_ECG_ZIP = Path(os.environ.get(
    "MIMIC_ECG_ZIP", str(MIMIC_ECG_DIR / "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"))).expanduser()
