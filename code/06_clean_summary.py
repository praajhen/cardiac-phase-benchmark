"""Descriptives (Table 2) and models after the exclusions."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import crm_io as io

DATASETS = ["autonomic-aging"]
REF_AGE = {"autonomic-aging": "Young 18-29"}
SEX_LABEL = {"autonomic-aging": {0: "male", 1: "female", 0.0: "male", 1.0: "female"}}
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

for ds in DATASETS:
    f = io.RESULTS / f"aim1_person_{ds}_clean.csv"
    if not f.exists():
        print(f"{f.name} not found, run 04_exclusions.py first")
        continue
    d = pd.read_csv(f)
    if ds in SEX_LABEL and "sex" in d.columns:
        d["sex"] = d["sex"].map(SEX_LABEL[ds]).fillna(d["sex"])
    num = [c for c in d.select_dtypes("number").columns if c not in ("Device", "device", "k_used")]
    print(f"\n===== {ds} (n = {len(d)}) =====")
    print("Columns used:", num)

    by_age = d.groupby("age_group")[num].agg(["mean", "std"])
    by_age.insert(0, ("n", ""), d.groupby("age_group").size())
    by_age.to_csv(io.RESULTS / f"aim1_descriptives_{ds}_clean.csv")
    print("\nBy age group (mean, SD):")
    print(by_age.round(2).T.to_string())

    if "sex" in d.columns:
        by_sex = d.groupby(["age_group", "sex"])[num].agg(["mean", "std"])
        by_sex.insert(0, ("n", ""), d.groupby(["age_group", "sex"]).size())
        by_sex.to_csv(io.RESULTS / f"aim1_descriptives_sex_{ds}_clean.csv")
        key = [c for c in num if c.startswith(("d1_end",))]
        print("\nBy age group and sex (mean, SD, n) for the end-minus-T-end measures:")
        print(by_sex[[("n", "")] + [(c, s) for c in key for s in ("mean", "std")]].round(2).to_string())

    outcomes = [c for c in num if c.startswith(("d1_", "d2_", "agreement", "kappa"))]
    sex_term = "C(sex, Treatment(reference='male'))" if ds == "autonomic-aging" else "C(sex)"
    terms = [f"C(age_group, Treatment(reference='{REF_AGE[ds]}'))", sex_term, "mean_hr"]
    if ds == "autonomic-aging" and "Device" in d.columns:
        terms.append("C(Device)")
    rows = []
    for dv in outcomes:
        m = smf.ols(f"{dv} ~ " + " + ".join(terms), data=d).fit(cov_type="HC3")
        ci = m.conf_int()
        for t in m.params.index:
            rows.append(dict(outcome=dv, term=t, estimate=m.params[t], ci_low=ci.loc[t, 0],
                             ci_high=ci.loc[t, 1], p=m.pvalues[t], n=int(m.nobs)))
    res = pd.DataFrame(rows)
    res.to_csv(io.RESULTS / f"aim1_models_all_{ds}_clean.csv", index=False)
    res["term"] = (res.term.str.replace(r"C\(age_group, Treatment\(reference='[^']+'\)\)", "age", regex=True)
                   .str.replace(r"C\(sex, Treatment\(reference='male'\)\)", "sex", regex=True))
    print("\nModels (estimate, 95% CI, p, n):")
    for dv, g in res.groupby("outcome", sort=False):
        print(f"\n{dv} (n = {g.n.iloc[0]})")
        for _, r in g.iterrows():
            print(f"  {r.term:30s} {r.estimate:8.2f}  95% CI {r.ci_low:.2f} to {r.ci_high:.2f}  p = {r.p:.3f}")