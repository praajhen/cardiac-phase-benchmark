"""Wavelet (NeuroKit2) vs trapezium-area T-wave end (Vazquez-Seisdedos et al., 2011), 30 people per age group."""
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.signal import butter, filtfilt
import wfdb
import crm_io as io

warnings.filterwarnings("ignore", category=DeprecationWarning)
N_PER_GROUP_AA = 30
SEED = 2027
CHANNELS = {"autonomic-aging": ["ECG1", "ECG2", "ECG"]}
SEX_LABEL = {0: "male", 1: "female", 0.0: "male", 1.0: "female"}


def trapezium_tend(ecg, fs, r, rn):
    i0, rr = int(r * fs), rn - r
    pr = ecg[max(i0 - int(0.15 * fs), 0):max(i0 - int(0.05 * fs), 1)]
    if len(pr) < 3:
        return np.nan
    base = np.median(pr)
    a, b = i0 + int(0.15 * fs), i0 + int(0.60 * rr * fs)
    if b <= a + 5 or b >= len(ecg):
        return np.nan
    dev = ecg[a:b] - base
    tp = a + np.argmax(np.abs(dev))
    sign = np.sign(ecg[tp] - base)
    e = min(tp + int(0.20 * fs), len(ecg) - 1)
    d = np.gradient(ecg[tp:e])
    if len(d) < 3:
        return np.nan
    xm = tp + np.argmin(sign * d)                   # steepest return towards baseline
    xr = min(xm + int(0.20 * fs), i0 + int(0.85 * rr * fs), len(ecg) - 1)
    if xr <= xm + 2:
        return np.nan
    xi = np.arange(xm, xr)
    area = 0.5 * np.abs(ecg[xm] - ecg[xi]) * (2 * xr - xi - xm)
    return (xm + np.argmax(area)) / fs


def person(ds, rid):
    beats, fs, dur = io.load_beats(ds, rid)
    _, _, names = io.record_info(ds, rid)
    ch = next(c for c in CHANNELS[ds] if c in names)
    rec = wfdb.rdrecord(str(io.RAW / ds / rid), channel_names=[ch])
    x = rec.p_signal[:, 0].astype(float)
    x[~np.isfinite(x)] = np.nanmedian(x)
    bb, aa = butter(2, [0.5 / (fs / 2), 20 / (fs / 2)], btype="band")
    ecg = filtfilt(bb, aa, x)
    v = beats[beats.ok].copy()
    v["tend_trap"] = [trapezium_tend(ecg, fs, r, rn) for r, rn in zip(v.r, v.r_next)]
    v["rt_dwt"] = (v.tend - v.r) * 1000
    v["rt_trap"] = (v.tend_trap - v.r) * 1000
    v = v[np.isfinite(v.rt_trap) & (v.rt_trap > 150) & (v.rt_trap < (v.r_next - v.r) * 1000)]
    return v, ecg, fs, ch


rng = np.random.default_rng(SEED)
todo = []
per_a = pd.read_csv(io.RESULTS / "aim1_person_autonomic-aging_clean.csv")
per_a["id"] = per_a[io.find_col(per_a, io.ID_COLS, "id")].map(lambda x: io.norm_id(x, "autonomic-aging"))
samp = pd.concat([g.sample(min(N_PER_GROUP_AA, len(g)), random_state=SEED) for _, g in per_a.groupby("age_group")])
todo += [("autonomic-aging", r) for r in samp.id]

rows = []
for i, (ds, rid) in enumerate(todo, 1):
    try:
        v, ecg, fs, ch = person(ds, rid)
    except Exception as e:
        print(f"{ds} {rid}: skipped ({e})")
        continue
    if len(v) < 50:
        continue
    diff = v.rt_trap - v.rt_dwt
    rows.append(dict(dataset=ds, id=rid, channel=ch, n_beats=len(v),
                     rt_dwt_ms=v.rt_dwt.median(), rt_trap_ms=v.rt_trap.median(),
                     diff_median_ms=diff.median(), abs_diff_median_ms=diff.abs().median(),
                     within_r=np.corrcoef(v.rt_dwt, v.rt_trap)[0, 1] if v.rt_dwt.std() > 0 else np.nan,
                     d1_minus_tend_dwt=300 - v.rt_dwt.median(), d1_minus_tend_trap=300 - v.rt_trap.median()))
    if i % 20 == 0:
        print(f"  {i}/{len(todo)}")

P = pd.DataFrame(rows)
meta = per_a.assign(dataset="autonomic-aging")
P = P.merge(meta[["dataset", "id", "age_group", "sex", "mean_hr"] + (["Device"] if "Device" in meta else [])],
            on=["dataset", "id"], how="left")
P.to_csv(io.RESULTS / "aim1d_tend_methods_person.csv", index=False)

for ds, g in P.groupby("dataset"):
    d = g.rt_trap_ms - g.rt_dwt_ms
    md, sd = d.mean(), d.std()
    print(f"\n===== {ds} (n = {len(g)}) =====")
    print(f"Person medians, trapezium minus wavelet: mean {md:.2f} ms (SD {sd:.2f}), "
          f"95% limits of agreement {md - 1.96 * sd:.2f} to {md + 1.96 * sd:.2f} ms, "
          f"r = {np.corrcoef(g.rt_trap_ms, g.rt_dwt_ms)[0, 1]:.2f}")
    print(f"Median absolute difference: {d.abs().median():.2f} ms; within 10 ms: {100 * (d.abs() <= 10).mean():.1f}%; "
          f"within 20 ms: {100 * (d.abs() <= 20).mean():.1f}%")
    print(f"Beat level, median within-person r: {g.within_r.median():.2f}; "
          f"median absolute beat difference: {g.abs_diff_median_ms.median():.2f} ms")
    print("D1 end minus T-end by age group, wavelet vs trapezium (mean, n):")
    print(g.groupby("age_group")[["d1_minus_tend_dwt", "d1_minus_tend_trap"]].agg(["mean", "count"]).round(2).to_string())
    # Categorical predictors are set up here, so the formula needs no C() (a variable
    # named C in the session, e.g. in Jupyter, would otherwise break the formula)
    gg = g.copy()
    gg["sex"] = pd.Categorical(gg["sex"].map(SEX_LABEL), categories=["male", "female"])
    ages = sorted(gg["age_group"].dropna().unique())
    ref = "Young 18-29"
    gg["age"] = pd.Categorical(gg["age_group"], categories=[ref] + [a for a in ages if a != ref])
    terms = "age + sex + mean_hr"
    if "Device" in gg:
        gg["device"] = gg["Device"].astype("Int64").astype(str)
        terms += " + device"
    for col, lab in [("d1_minus_tend_dwt", "wavelet"), ("d1_minus_tend_trap", "trapezium")]:
        mm = smf.ols(f"{col} ~ {terms}", data=gg).fit(cov_type="HC3")
        ci = mm.conf_int()
        print(f"  Model with {lab} T-end (n = {int(mm.nobs)}):")
        for t in mm.params.index:
            if t.startswith(("age", "sex", "device")) or t == "mean_hr":
                print(f"    {t:26s} {mm.params[t]:8.2f}  95% CI {ci.loc[t, 0]:.2f} to {ci.loc[t, 1]:.2f}  p = {mm.pvalues[t]:.3f}")
