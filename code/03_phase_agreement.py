"""Per-person agreement between the fixed 300 ms window (D1) and the beat-by-beat T-wave end (D2)."""
import numpy as np
import pandas as pd
import crm_io as io

DS = "autonomic-aging"
FIXED_MS = 300


def load_valid_beats():
    beats = {}
    for f in sorted((io.DERIVED / DS).glob("*_beats.csv")):
        rid = f.name.replace("_beats.csv", "")
        b = pd.read_csv(f)
        b = b[b["valid"]].dropna(subset=["rr_ms", "rt_ms"])
        if len(b) > 50:
            beats[rid] = b
    return beats


def agreement(s_a, s_b, rr):
    """Time-weighted agreement (%) and kappa for two systole definitions."""
    total = rr.sum()
    p_o = 1 - np.abs(s_a - s_b).sum() / total
    p_a, p_b = s_a.sum() / total, s_b.sum() / total
    p_e = p_a * p_b + (1 - p_a) * (1 - p_b)
    return 100 * p_o, (p_o - p_e) / (1 - p_e)


def person_metrics(b):
    rr = b["rr_ms"].to_numpy()
    rt = b["rt_ms"].to_numpy()
    s1 = np.minimum(FIXED_MS, rr)   # D1 fixed window
    s2 = rt                         # D2 R-peak to T-wave end
    a12, k12 = agreement(s1, s2, rr)
    return {
        "n_cycles": len(rr),
        "mean_hr": 60000 / rr.mean(),
        "median_rr": np.median(rr),
        "median_rt": np.median(rt),
        "d1_end_minus_tend_ms": np.mean(s1 - s2),
        "pct_cycles_d1_ends_before_tend": 100 * np.mean(s1 < s2),
        "d2_systole_missed_by_d1_pct": 100 * np.maximum(0, s2 - s1).sum() / s2.sum(),
        "d1_systole_after_tend_pct": 100 * np.maximum(0, s1 - s2).sum() / s1.sum(),
        "agree_d1_d2": a12, "kappa_d1_d2": k12,
    }


beats = load_valid_beats()
df = pd.DataFrame([{"id": rid, **person_metrics(b)} for rid, b in beats.items()])

info = pd.read_csv(io.RAW / DS / "subject-info.csv")
info["id"] = info["ID"].map(lambda x: f"{int(x):04d}")
df = df.merge(info[["id", "Age_group", "Sex", "Device"]], on="id")
df["age_group"] = pd.cut(df["Age_group"], bins=[0, 3, 8, 15],
                         labels=["Young 18-29", "Middle 30-54", "Older 55-92"])
df["sex"] = df["Sex"]
df.to_csv(io.RESULTS / f"aim1_person_{DS}.csv", index=False)
print(f"Saved person table: n = {len(df)}")
print(df.groupby("age_group", observed=True).size().to_string())
