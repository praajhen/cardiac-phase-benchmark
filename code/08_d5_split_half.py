"""Split-half check of D5: cut-off from one half of the recording, tested on the other half."""
import numpy as np
import pandas as pd
import crm_io as io

DATASETS = ["autonomic-aging"]
SEX_LABEL = {"autonomic-aging": {0: "male", 1: "female", 0.0: "male", 1.0: "female"}}
D1_S = 0.300
GAP_S = 0.050
MIN_BEATS_HALF = 50
pd.set_option("display.width", 200)


def load_clean(ds):
    d = pd.read_csv(io.RESULTS / f"aim1_person_{ds}_clean.csv")
    idc = io.find_col(d, io.ID_COLS, "person id")
    d["id"] = d[idc].map(lambda x: io.norm_id(x, ds))
    if ds in SEX_LABEL:
        d["sex"] = d["sex"].map(SEX_LABEL[ds]).fillna(d["sex"])
    return d


def metrics(rr, s2, end):
    """Same measures as 07_definitions.py."""
    end = np.minimum(end, rr)
    diff = end - s2
    start = end + GAP_S
    length = np.maximum(rr - start, 1e-6)
    return dict(end_minus_tend_ms=1000 * np.median(diff),
                systole_missed_pct=100 * np.sum(np.maximum(0, s2 - end)) / np.sum(s2),
                systole_overshoot_pct=100 * np.sum(np.maximum(0, end - s2)) / np.sum(end),
                agreement_pct=100 * (1 - np.mean(np.abs(diff) / rr)),
                dia_after50_contam_pct=100 * np.sum(np.clip(s2 - start, 0, length)) / np.sum(length))


for ds in DATASETS:
    per = load_clean(ds)
    rows = []
    for rid in per.id:
        try:
            b, _, _ = io.load_beats(ds, rid)
        except Exception as e:
            print(f"{ds} {rid}: skipped ({e})")
            continue
        b = b[b.ok].sort_values("r")
        if len(b) < 2 * MIN_BEATS_HALF:
            continue
        rr = (b.r_next - b.r).to_numpy()
        s2 = (b.tend - b.r).to_numpy()
        h = len(rr) // 2
        halves = [(slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))]
        res = {"cross": [], "within": [], "d1": []}
        drift = abs(np.median(s2[:h]) - np.median(s2[h:])) * 1000
        for train, test in halves:
            cut = np.median(s2[train])
            res["cross"].append(metrics(rr[test], s2[test], np.full_like(rr[test], cut)))
            res["within"].append(metrics(rr[test], s2[test], np.full_like(rr[test], np.median(s2[test]))))
            res["d1"].append(metrics(rr[test], s2[test], np.full_like(rr[test], D1_S)))
        row = dict(id=rid, n_beats=len(rr), drift_ms=drift)
        for k, v in res.items():
            for m in v[0]:
                row[f"{k}_{m}"] = np.mean([x[m] for x in v])
        rows.append(row)

    P = pd.DataFrame(rows).merge(per[["id", "age_group", "sex"]], on="id")
    P.to_csv(io.RESULTS / f"aim1e_d5_split_person_{ds}.csv", index=False)

    print(f"\n===== {ds}: D5 split-half check (n = {len(P)} people with at least "
          f"{MIN_BEATS_HALF} valid beats per half) =====")
    print("Drift of the median R-to-T-end between halves (ms): "
          f"median {P.drift_ms.median():.2f}, 90th percentile {P.drift_ms.quantile(0.9):.2f}, "
          f"max {P.drift_ms.max():.2f}; more than 10 ms in {100 * (P.drift_ms > 10).mean():.1f}% of people")
    cols = ["systole_missed_pct", "systole_overshoot_pct", "agreement_pct", "dia_after50_contam_pct",
            "end_minus_tend_ms"]
    for lab, pre in [("D5 from the other half (out-of-sample)", "cross_"),
                     ("D5 from the same half (in-sample)", "within_"),
                     ("D1 fixed 300 ms, same beats", "d1_")]:
        print(f"\n{lab}: mean by age group (n)")
        t = P.groupby("age_group")[[pre + c for c in cols]].mean().round(2)
        t.columns = cols
        t.insert(0, "n", P.groupby("age_group").size())
        print(t.to_string())
    d = P.cross_systole_missed_pct - P.within_systole_missed_pct
    print(f"\nOut-of-sample minus in-sample systole missed (percentage points): mean {d.mean():.2f}, "
          f"SD {d.std():.2f}, max {d.max():.2f} (n = {len(P)})")
    print(f"Out-of-sample |end minus T-wave end|: median {P.cross_end_minus_tend_ms.abs().median():.2f} ms, "
          f"more than 10 ms in {100 * (P.cross_end_minus_tend_ms.abs() > 10).mean():.1f}% of people")