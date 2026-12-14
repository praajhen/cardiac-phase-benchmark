"""Systole definitions D1 to D5 and diastole windows against the beat-by-beat T-wave end (Tables 3 and S1)."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import crm_io as io

DATASETS = ["autonomic-aging"]
REF_AGE = {"autonomic-aging": "Young 18-29"}
SEX_LABEL = {"autonomic-aging": {0: "male", 1: "female", 0.0: "male", 1.0: "female"}}
D1_S = 0.300
D4_FRACTION = 0.20
GAP_S = 0.050
pd.set_option("display.width", 200)


def load_clean(ds):
    d = pd.read_csv(io.RESULTS / f"aim1_person_{ds}_clean.csv")
    idc = io.find_col(d, io.ID_COLS, "person id")
    d["id"] = d[idc].map(lambda x: io.norm_id(x, ds))
    if ds in SEX_LABEL:
        d["sex"] = d["sex"].map(SEX_LABEL[ds]).fillna(d["sex"])
    return d


def beats_valid(ds, rid):
    b, _, _ = io.load_beats(ds, rid)
    b = b[b.ok]
    rr = (b.r_next - b.r).to_numpy()
    s2 = (b.tend - b.r).to_numpy()
    return rr, s2


# k for D3, leave-one-out within the dataset
people, k_loo = {}, {}
for ds in DATASETS:
    per = load_clean(ds)
    data = {}
    for rid in per.id:
        try:
            rr, s2 = beats_valid(ds, rid)
            if len(rr) >= 50:
                data[rid] = (rr, s2)
        except Exception as e:
            print(f"{ds} {rid}: skipped ({e})")
    people[ds] = (per, data)
    ids = list(data)
    ratio = np.array([np.median(data[r][1] / data[r][0]) for r in ids])
    k_loo[ds] = {r: float(np.median(np.delete(ratio, i))) for i, r in enumerate(ids)}
    kv = np.array(list(k_loo[ds].values()))
    print(f"{ds}: {len(data)} people, leave-one-out k median {np.median(kv):.4f} (range {kv.min():.4f} to {kv.max():.4f})")


def metrics(rr, s2, end):
    end = np.minimum(end, rr)
    diff = end - s2
    out = dict(end_minus_tend_ms=1000 * np.median(diff), sd_end_minus_tend_ms=1000 * np.std(diff),
               systole_missed_pct=100 * np.sum(np.maximum(0, s2 - end)) / np.sum(s2),
               systole_overshoot_pct=100 * np.sum(np.maximum(0, end - s2)) / np.sum(end),
               agreement_pct=100 * (1 - np.mean(np.abs(diff) / rr)))
    for name, start in [("after0", end), ("after50", end + GAP_S)]:
        length = np.maximum(rr - start, 1e-6)
        out[f"dia_{name}_contam_pct"] = 100 * np.sum(np.clip(s2 - start, 0, length)) / np.sum(length)
    start = rr - end
    out["dia_endeq_contam_pct"] = 100 * np.sum(np.clip(s2 - start, 0, end)) / np.sum(end)
    return out


for ds in DATASETS:
    per, data = people[ds]
    rows = []
    for rid, (rr, s2) in data.items():
        ends = {"D1": np.full_like(rr, D1_S), "D2": s2, "D3": k_loo[ds][rid] * rr,
                "D4": np.full_like(rr, D4_FRACTION * rr.mean()), "D5": np.full_like(rr, np.median(s2))}
        for dname, end in ends.items():
            rows.append(dict(id=rid, definition=dname, k_used=k_loo[ds][rid], **metrics(rr, s2, end)))
    long = pd.DataFrame(rows).merge(per[["id", "age_group", "sex", "mean_hr"] +
                                        (["Device"] if "Device" in per.columns else [])], on="id")
    long.to_csv(io.RESULTS / f"aim1c_person_{ds}.csv", index=False)

    cols = [c for c in long.columns if c.endswith(("_ms", "_pct"))]
    summ = long.groupby(["definition", "age_group"])[cols].agg(["mean", "std"])
    summ.insert(0, ("n", ""), long.groupby(["definition", "age_group"]).size())
    summ.to_csv(io.RESULTS / f"aim1c_summary_{ds}.csv")
    print(f"\n===== {ds} (D3 k leave-one-out, median {np.median(list(k_loo[ds].values())):.4f}; D4 = {100 * D4_FRACTION:.0f}% of mean RR) =====")
    print("Means by definition and age group (SD in the csv):")
    print(long.groupby(["definition", "age_group"])[cols].mean().round(2).to_string())

    terms = [f"C(age_group, Treatment(reference='{REF_AGE[ds]}'))",
             "C(sex, Treatment(reference='male'))" if ds in SEX_LABEL else "C(sex)", "mean_hr"]
    if "Device" in long.columns:
        terms.append("C(Device)")
    out = []
    for dname in ["D1", "D3", "D4", "D5"]:
        dd = long[long.definition == dname]
        for dv in ["end_minus_tend_ms", "systole_missed_pct", "dia_after0_contam_pct"]:
            m = smf.ols(f"{dv} ~ " + " + ".join(terms), data=dd).fit(cov_type="HC3")
            ci = m.conf_int()
            print(f"\n{dname} {dv} (n = {int(m.nobs)})")
            for t in m.params.index:
                lab = (t.replace(terms[0], "age").replace("C(sex, Treatment(reference='male'))", "sex"))
                print(f"  {lab:28s} {m.params[t]:8.2f}  95% CI {ci.loc[t, 0]:.2f} to {ci.loc[t, 1]:.2f}  p = {m.pvalues[t]:.3f}")
                out.append(dict(definition=dname, outcome=dv, term=lab, estimate=m.params[t],
                                ci_low=ci.loc[t, 0], ci_high=ci.loc[t, 1], p=m.pvalues[t], n=int(m.nobs)))
    pd.DataFrame(out).to_csv(io.RESULTS / f"aim1c_models_{ds}.csv", index=False)