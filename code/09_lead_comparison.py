"""ECG1 vs ECG2: agreement of the person median R-to-T-end in people recorded with both leads."""
import warnings
import numpy as np
import pandas as pd
import wfdb
from scipy import stats

warnings.filterwarnings("ignore")

import crm_ecg
import crm_io as io

aging_dir = io.RAW / "autonomic-aging"
N_PER_GROUP = 20
SEED = 2027

# ---- Metadata ----
info = pd.read_csv(aging_dir / "subject-info.csv")
info = info[info["Age_group"].notna() & info["Sex"].notna()].copy()
info["id"] = info["ID"].map(lambda x: f"{int(x):04d}")
info["age_group"] = pd.cut(info["Age_group"], bins=[0, 3, 8, 15],
                           labels=["Young 18-29", "Middle 30-54", "Older 55-92"])

# ---- Which channels does each recording have? (reads headers only) ----
chans = {rid: set(wfdb.rdheader(str(aging_dir / rid)).sig_name) for rid in info["id"]}
info["setup"] = info["id"].map(
    lambda r: "ECG1+ECG2" if {"ECG1", "ECG2"} <= chans[r] else ("ECG only" if "ECG" in chans[r] else "other"))
print("Channel setup by device:")
print(pd.crosstab(info["Device"], info["setup"], margins=True))
print("\nChannel setup by age group:")
print(pd.crosstab(info["age_group"], info["setup"], margins=True))
info[["id", "Device", "setup"]].to_csv(io.RESULTS / "channel_setup.csv", index=False)

# ---- Sample people who have both leads, stratified by age group ----
both = info[info["setup"] == "ECG1+ECG2"]
sample = pd.concat([g.sample(n=min(N_PER_GROUP, len(g)), random_state=SEED)
                    for _, g in both.groupby("age_group", observed=True)])
print(f"\nSampled {len(sample)} people with both leads")

# ---- Delineate both leads ----
rows = []
for i, (_, s) in enumerate(sample.iterrows(), 1):
    rid = s["id"]
    row = {"id": rid, "age_group": s["age_group"], "sex": s["Sex"], "device": s["Device"]}
    try:
        rec = wfdb.rdrecord(str(aging_dir / rid))
        for ch in ["ECG1", "ECG2"]:
            ecg = rec.p_signal[:, rec.sig_name.index(ch)]
            r, toff, chunk = crm_ecg.delineate_ecg(ecg, rec.fs)
            beats = crm_ecg.beat_table(r, toff, chunk, rec.fs)
            v = beats[beats["valid"]]
            row[f"{ch}_pct_valid"] = round(100 * beats["valid"].mean(), 1)
            row[f"{ch}_median_rt"] = v["rt_ms"].median()
            row[f"{ch}_quality"] = round(crm_ecg.ecg_quality(ecg, rec.fs), 3)
        row["error"] = ""
    except Exception as e:
        row["error"] = str(e)[:200]
    rows.append(row)
    print(f"{i}/{len(sample)} {rid}: ECG1 {row.get('ECG1_median_rt', '-')} ms, "
          f"ECG2 {row.get('ECG2_median_rt', '-')} ms")

df = pd.DataFrame(rows)
df.to_csv(io.RESULTS / "lead_comparison.csv", index=False)

# ---- Agreement ----
ok = df.dropna(subset=["ECG1_median_rt", "ECG2_median_rt"]).copy()
ok["diff"] = ok["ECG2_median_rt"] - ok["ECG1_median_rt"]
ok["mean_rt"] = (ok["ECG1_median_rt"] + ok["ECG2_median_rt"]) / 2
d = ok["diff"]
r_val, p_val = stats.pearsonr(ok["ECG1_median_rt"], ok["ECG2_median_rt"])

print(f"\nn = {len(ok)} people with both leads analysed")
print(f"Mean difference ECG2 - ECG1: {d.mean():.2f} ms (SD {d.std():.2f})")
print(f"95% limits of agreement: {d.mean() - 1.96 * d.std():.2f} to {d.mean() + 1.96 * d.std():.2f} ms")
print(f"Correlation: r = {r_val:.2f}, p = {p_val:.3g}")
print("\nDifference by age group:")
print(ok.groupby("age_group", observed=True)["diff"].agg(["count", "mean", "std"]).round(2).to_string())
print("\nDifference by device:")
print(ok.groupby("device")["diff"].agg(["count", "mean", "std"]).round(2).to_string())
print("\nValid beats and quality by lead (means):")
print(df[["ECG1_pct_valid", "ECG2_pct_valid", "ECG1_quality", "ECG2_quality"]].mean().round(2).to_string())
print("Errors:", (df["error"] != "").sum())
