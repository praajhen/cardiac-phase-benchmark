"""Paths and helpers for reading the raw records and the beat tables."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import wfdb

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE = Path(__file__).resolve().parents[1]   # repository folder
RAW = BASE / "data" / "raw"                  # PhysioNet records: data/raw/autonomic-aging/
DERIVED = BASE / "data" / "derived"          # beat tables made by 02_delineate_ecg.py
RESULTS = BASE / "results"
FIGURES = BASE / "figures"
for _d in (DERIVED, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

ID_COLS = ["id", "ID"]


def find_col(df, candidates, what, required=True):
    low = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    if required:
        raise KeyError(f"No column for {what}. Columns are: {list(df.columns)}")
    return None


def norm_id(x, dataset):
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if dataset == "autonomic-aging" and s.isdigit():
        s = s.zfill(4)
    return s


def record_info(dataset, rid):
    h = wfdb.rdheader(str(RAW / dataset / rid))
    return h.fs, h.sig_len / h.fs, list(h.sig_name)


def load_beats(dataset, rid):
    """Beat table in seconds: R-peak, next R-peak, T-wave end and a validity flag."""
    fs, dur, _ = record_info(dataset, rid)
    b = pd.read_csv(DERIVED / dataset / f"{rid}_beats.csv").sort_values("r_time_s").reset_index(drop=True)
    r = b["r_time_s"].to_numpy(float)
    t = b["t_end_sample"].to_numpy(float) / fs
    ok = b["valid"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"]).to_numpy()
    r_next = np.append(r[1:], np.nan)
    rr = r_next - r
    med = pd.Series(rr).rolling(21, center=True, min_periods=5).median().to_numpy()
    ok = ok & np.isfinite(t) & np.isfinite(rr) & (rr > 0.3) & (rr < 2.0) & (np.abs(rr - med) < 0.2 * med)
    sys_len = t - r
    ok = ok & (sys_len > 0.15) & (sys_len < rr)
    return pd.DataFrame({"r": r, "r_next": r_next, "tend": t, "ok": ok}), fs, dur
