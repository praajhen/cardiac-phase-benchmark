"""Exclusion rule: median R-to-T-end more than 4 robust SDs from the value predicted by heart rate."""
import numpy as np
import pandas as pd
from scipy.stats import theilslopes
import crm_io as io

DS = "autonomic-aging"
CUTOFF_SD = 4.0


def person_values(rid):
    beats, fs, dur = io.load_beats(DS, rid)
    v = beats[beats.ok]
    rr = (v.r_next - v.r).to_numpy()
    rt = ((v.tend - v.r) * 1000).to_numpy()
    return dict(id=rid, n_valid=len(v), pct_valid=100 * len(v) / max(len(beats), 1),
                mean_hr=60 / np.mean(rr), median_rt_ms=np.median(rt))


ids = sorted(p.name.replace("_beats.csv", "") for p in (io.DERIVED / DS).glob("*_beats.csv"))
rows = []
for rid in ids:
    try:
        rows.append(person_values(rid))
    except Exception as e:
        print(f"Could not read a beat table ({e})")
pv = pd.DataFrame(rows).dropna(subset=["mean_hr", "median_rt_ms"])

# Theil-Sen line across people; robust SD = 1.4826 x MAD of the residuals
slope, inter, _, _ = theilslopes(pv.median_rt_ms, pv.mean_hr)
pv["pred_rt_ms"] = inter + slope * pv.mean_hr
pv["resid_ms"] = pv.median_rt_ms - pv.pred_rt_ms
rsd = 1.4826 * np.median(np.abs(pv.resid_ms - np.median(pv.resid_ms)))
pv["resid_sd"] = pv.resid_ms / rsd if rsd > 0 else 0.0
pv["exclude"] = pv.resid_sd.abs() > CUTOFF_SD
pv.to_csv(io.RESULTS / f"aim1_exclusions_{DS}.csv", index=False)
print(f"Theil-Sen: RT = {inter:.2f} + {slope:.2f} x HR; robust SD = {rsd:.2f} ms (n = {len(pv)})")
print(f"Excluded: {pv.exclude.sum()}")

per = pd.read_csv(io.RESULTS / f"aim1_person_{DS}.csv")
per["_id"] = per[io.find_col(per, io.ID_COLS, "person id")].map(lambda x: io.norm_id(x, DS))
clean = per[~per._id.isin(set(pv.loc[pv.exclude, "id"]))].drop(columns="_id")
clean.to_csv(io.RESULTS / f"aim1_person_{DS}_clean.csv", index=False)
print(f"People: {len(per)} before, {len(clean)} after exclusion")
