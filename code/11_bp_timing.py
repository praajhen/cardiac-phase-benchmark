"""Finger blood pressure timing (foot, peak, dicrotic notch) compared with the R-to-T-end interval."""
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import pearsonr, spearmanr
import wfdb
import crm_io as io

warnings.filterwarnings("ignore", category=DeprecationWarning)
DS = "autonomic-aging"
BP_CHANNEL = "NIBP"
LOWPASS_HZ = 15
REDO = False             # True: recompute beat files that already exist
ONLY_MINIMUM = True      # person summaries use only beats with a clear notch (pressure minimum)

# plausibility limits (ms or mmHg)
PAT_MS = (120, 500)
EJECT_MS = (150, 450)
PP_MMHG = (15, 150)
MIN_REBOUND_MMHG = 0.5   # rise after a pressure minimum for it to count as the dicrotic notch


def detect(bp, fs, beats):
    """Landmarks for every beat. bp: filtered pressure, beats: table from io.load_beats."""
    d1 = np.gradient(bp) * fs
    d2 = np.gradient(d1) * fs
    ms = fs / 1000
    n = len(bp)
    out = []
    for r, rn, te, ok in beats[["r", "r_next", "tend", "ok"]].itertuples(index=False):
        row = dict(r_s=r, rr_ms=(rn - r) * 1000, rt_ms=(te - r) * 1000, ecg_ok=ok,
                   pat_ms=np.nan, eject_ms=np.nan, r_notch_ms=np.nan, r_peak_ms=np.nan,
                   sbp=np.nan, dbp=np.nan, notch_type="", bp_ok=False)
        if not ok or not np.isfinite(rn):
            out.append(row)
            continue
        i0 = int(r * fs)
        a, b = i0 + int(100 * ms), min(i0 + int(450 * ms), int(rn * fs) + int(150 * ms))
        if b >= n - int(600 * ms) or b - a < 10:
            out.append(row)
            continue
        m = a + np.argmax(d1[a:b])                       # steepest upstroke
        lo = max(m - int(250 * ms), i0)
        f0 = lo + np.argmin(bp[lo:m + 1])                # pressure minimum before it
        if d1[m] <= 0:
            out.append(row)
            continue
        foot = m - (bp[m] - bp[f0]) / d1[m] * fs         # tangent meets the minimum (samples)
        pk = m + np.argmax(bp[m:m + int(300 * ms)])
        rr_s = rn - r
        c = pk + int(80 * ms)
        e = int(foot) + int(min(500, 0.75 * rr_s * 1000) * ms)
        if e - c < 10:
            out.append(row)
            continue
        # notch: the local pressure minimum followed by the largest rebound (the
        # dicrotic wave); if there is no minimum, the second-derivative maximum
        seg = bp[c:e]
        mins, _ = find_peaks(-seg, prominence=0.2)
        ntype, nt = "inflection", None
        if len(mins):
            w = int(150 * ms)
            reb = np.array([seg[j:j + w].max() - seg[j] for j in mins])
            if reb.max() >= MIN_REBOUND_MMHG:
                nt, ntype = c + mins[np.argmax(reb)], "minimum"
        if nt is None:
            nt = c + np.argmax(d2[c:e])
        pat = (foot - i0) / ms
        ej = (nt - foot) / ms
        pp = bp[pk] - bp[f0]
        good = (PAT_MS[0] <= pat <= PAT_MS[1] and EJECT_MS[0] <= ej <= EJECT_MS[1]
                and PP_MMHG[0] <= pp <= PP_MMHG[1] and foot > f0
                and (ntype == "minimum" or d2[nt] > 0))
        row.update(pat_ms=pat, eject_ms=ej, r_notch_ms=(nt - i0) / ms, r_peak_ms=(pk - i0) / ms,
                   sbp=bp[pk], dbp=bp[f0], notch_type=ntype, bp_ok=bool(good))
        out.append(row)
    return pd.DataFrame(out)


def load_bp(rid):
    fs, dur, names = io.record_info(DS, rid)
    if BP_CHANNEL not in names:
        return None, fs
    rec = wfdb.rdrecord(str(io.RAW / DS / rid), channel_names=[BP_CHANNEL])
    x = rec.p_signal[:, 0].astype(float)
    bad = ~np.isfinite(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    bb, aa = butter(4, LOWPASS_HZ / (fs / 2))
    return filtfilt(bb, aa, x), fs


# ---------- 1. beat-level landmarks ----------
excl = pd.read_csv(io.RESULTS / f"aim1_exclusions_{DS}.csv", dtype={"id": str})
excl["id"] = excl.id.map(lambda x: io.norm_id(x, DS))
ids = sorted(excl.loc[~excl.exclude, "id"])
print(f"People to process: {len(ids)}")
for k, rid in enumerate(ids, 1):
    of = io.DERIVED / DS / f"{rid}_bp.csv"
    if of.exists() and not REDO:
        continue
    try:
        beats, fs, dur = io.load_beats(DS, rid)
        bp, fs = load_bp(rid)
        if bp is None:
            print(f"{rid}: no {BP_CHANNEL} channel")
            continue
        detect(bp, fs, beats).to_csv(of, index=False)
    except Exception as e:
        print(f"{rid}: error ({e})")
    if k % 50 == 0:
        print(f"  {k}/{len(ids)}")

# ---------- 2. person summaries ----------
per = pd.read_csv(io.RESULTS / f"aim1_person_{DS}_clean.csv")
pid = io.find_col(per, io.ID_COLS, "person id")
per["id"] = per[pid].map(lambda x: io.norm_id(x, DS))
rows = []
for rid in per.id:
    of = io.DERIVED / DS / f"{rid}_bp.csv"
    if not of.exists():
        continue
    b = pd.read_csv(of)
    v = b[b.ecg_ok & b.bp_ok]
    pct_min = 100 * (v.notch_type == "minimum").mean() if len(v) else np.nan
    if ONLY_MINIMUM:
        v = v[v.notch_type == "minimum"]
    if len(v) < 50:
        rows.append(dict(id=rid, n_bp=len(v), pct_bp=100 * len(v) / max(b.ecg_ok.sum(), 1), pct_notch_minimum=pct_min))
        continue
    rs = spearmanr(v.rt_ms, v.eject_ms).statistic if v.rt_ms.std() > 0 else np.nan
    rows.append(dict(id=rid, n_bp=len(v), pct_bp=100 * len(v) / max(b.ecg_ok.sum(), 1), pct_notch_minimum=pct_min,
                     bp_rt_ms=v.rt_ms.median(), pat_ms=v.pat_ms.median(), eject_ms=v.eject_ms.median(),
                     r_notch_ms=v.r_notch_ms.median(), r_peak_ms=v.r_peak_ms.median(),
                     sbp=v.sbp.median(), dbp=v.dbp.median(), within_rho_rt_eject=rs,
                     notch_after_300_pct=100 * (v.r_notch_ms > 300).mean(),
                     notch_after_tend_ms=(v.r_notch_ms - v.rt_ms).median()))
bpp = pd.DataFrame(rows)
d = per.merge(bpp, on="id", how="left")
d["sex_label"] = d["sex"].map({0: "male", 1: "female", 0.0: "male", 1.0: "female"})
d.to_csv(io.RESULTS / f"aim4_bp_person_{DS}.csv", index=False)
ok = d[d.n_bp >= 50].copy()
print(f"\nPeople with at least 50 beats with good pressure landmarks: n = {len(ok)} of {len(d)}")
print("Share of ECG-valid beats with good pressure landmarks, by age group (mean, SD, n):")
print(d.groupby("age_group").pct_bp.agg(["mean", "std", "count"]).round(2).to_string())
print("Share of good beats whose notch is a clear pressure minimum, by age group (mean, SD, n):")
print(d.groupby("age_group").pct_notch_minimum.agg(["mean", "std", "count"]).round(2).to_string())

meas = ["bp_rt_ms", "pat_ms", "eject_ms", "r_peak_ms", "r_notch_ms", "notch_after_tend_ms",
        "notch_after_300_pct", "within_rho_rt_eject", "sbp", "dbp"]
print("\nPerson medians by age group (mean, SD):")
t = ok.groupby("age_group")[meas].agg(["mean", "std"])
t.insert(0, ("n", ""), ok.groupby("age_group").size())
print(t.round(2).T.to_string())
print("\nBy sex (mean, SD):")
t = ok.groupby("sex_label")[meas[:6]].agg(["mean", "std"])
t.insert(0, ("n", ""), ok.groupby("sex_label").size())
print(t.round(2).T.to_string())

# ---------- 3. does R-to-T-end track ejection across people? ----------
r1 = pearsonr(ok.bp_rt_ms, ok.eject_ms)
hr_fit = lambda y: smf.ols(f"{y} ~ mean_hr", data=ok).fit().resid
r2 = pearsonr(hr_fit("bp_rt_ms"), hr_fit("eject_ms"))
print(f"\nBetween people, R-to-T-end vs ejection time: r = {r1.statistic:.2f} (p = {r1.pvalue:.3g}, n = {len(ok)})")
print(f"Same, after removing heart rate from both: r = {r2.statistic:.2f} (p = {r2.pvalue:.3g}, n = {len(ok)})")
w = ok.within_rho_rt_eject.dropna()
print(f"Within people, beat-to-beat Spearman rho: median {w.median():.2f} (IQR {w.quantile(0.25):.2f} to "
      f"{w.quantile(0.75):.2f}, n = {len(w)})")

# ---------- 4. same model as Aim 1 for each pressure measure ----------
terms = "C(age_group, Treatment(reference='Young 18-29')) + C(sex) + mean_hr + C(Device)"
rows = []
for dv in ["eject_ms", "pat_ms", "r_notch_ms", "notch_after_tend_ms"]:
    m = smf.ols(f"{dv} ~ {terms}", data=ok).fit(cov_type="HC3")
    ci = m.conf_int()
    print(f"\n{dv} (n = {int(m.nobs)})")
    for tm in m.params.index:
        lab = tm.replace("C(age_group, Treatment(reference='Young 18-29'))", "age")
        print(f"  {lab:28s} {m.params[tm]:8.2f}  95% CI {ci.loc[tm, 0]:.2f} to {ci.loc[tm, 1]:.2f}  p = {m.pvalues[tm]:.3f}")
        rows.append(dict(outcome=dv, term=lab, estimate=m.params[tm], ci_low=ci.loc[tm, 0],
                         ci_high=ci.loc[tm, 1], p=m.pvalues[tm], n=int(m.nobs)))
pd.DataFrame(rows).to_csv(io.RESULTS / f"aim4_bp_models_{DS}.csv", index=False)
