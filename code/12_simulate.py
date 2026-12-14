"""Monte Carlo simulations on real heartbeat timing (Table 1 design): false positives, power, bias, coverage."""
import os
import glob
import time
import numpy as np
import pandas as pd

import crm_io as io
import crm_sim as cs

base = str(io.BASE / "data")
res_dir = str(io.RESULTS)

# ---------------- settings ----------------
DATASETS = ["autonomic-aging"]
QUICK = False            # True = few repetitions, to test speed
SEED = 2027
VERSION = "v4"
N_TRIALS = [50, 100, 200, 400]
N_PEOPLE = {"autonomic-aging": [20, 40]}   # per simulated study
SCHEDULES = ["random", "isi"]
LEVELS = [1, 2]
GENS = ["G1", "G2", "G3", "G3n"]
EFFECTS = [0.05, 0.1, 0.2]
REPS_NULL = 200 if QUICK else 5000
REPS_EFFECT = 100 if QUICK else 1000
# ------------------------------------------

rng = np.random.default_rng(SEED)


def mcse_prop(x):
    """Monte Carlo SE of a proportion (rejection rate or coverage)."""
    x = np.asarray(x, float)
    n = len(x)
    return np.sqrt(x.mean() * (1 - x.mean()) / n) if n else np.nan


os.makedirs(res_dir, exist_ok=True)

info = pd.read_csv(os.path.join(base, "raw", "autonomic-aging", "subject-info.csv"))
aa_age = {f"{int(i):04d}": a for i, a in zip(info["ID"], info["Age_group"])}


def age_group_of(dataset, rid):
    band = aa_age.get(rid, np.nan)
    if np.isnan(band):
        return None
    return "Young 18-29" if band <= 3 else ("Middle 30-54" if band <= 8 else "Older 55-92")


for dataset in DATASETS:
    print(f"\n================ {dataset} ================")

    # Load people, grouped by age
    groups = {}
    for f in sorted(glob.glob(os.path.join(base, "derived", dataset, "*_beats.csv"))):
        rid = os.path.basename(f).replace("_beats.csv", "")
        g = age_group_of(dataset, rid)
        if g is None:
            continue
        p = cs.prepare_person(pd.read_csv(f))
        p["id"] = rid
        if len(p["vidx"]) >= 200:
            groups.setdefault(g, []).append(p)
    for g, lst in groups.items():
        print(f"{g}: {len(lst)} people")

    # D3 proportion: each person's leave-one-out k from Aim 1 (07_definitions.py)
    kdf = pd.read_csv(os.path.join(res_dir, f"aim1c_person_{dataset}.csv"), dtype={"id": str})
    kdf["id"] = kdf["id"].str.zfill(4)
    k_by_id = kdf.drop_duplicates("id").set_index("id")["k_used"].to_dict()
    k = float(np.median(list(k_by_id.values())))   # used only for people missing from aim1c
    # Keep only the analysed sample (people in aim1c), so excluded outliers do not enter the simulation
    n_drop = sum(p["id"] not in k_by_id for lst in groups.values() for p in lst)
    groups = {g: [p for p in lst if p["id"] in k_by_id] for g, lst in groups.items()}
    for lst in groups.values():
        for p in lst:
            p["k"] = k_by_id[p["id"]]
    print(f"D3 uses leave-one-out k per person (median {k:.4f}); "
          f"{n_drop} people not in the analysed sample were left out")
    for g, lst in groups.items():
        print(f"{g}: {len(lst)} people in the simulation")

    # Conditions
    conds = []
    for group, persons in groups.items():
        for level in LEVELS:
            for schedule in SCHEDULES:
                for n_people in [n for n in N_PEOPLE[dataset] if n <= len(persons)]:
                    for n_trials in N_TRIALS:
                        conds.append((group, level, schedule, n_people, n_trials, "null", 0.0, REPS_NULL))
                        for gen in GENS:
                            for b in EFFECTS:
                                conds.append((group, level, schedule, n_people, n_trials, gen, b, REPS_EFFECT))
    total_reps = sum(c[-1] for c in conds)
    print(f"{len(conds)} conditions, {total_reps} repetitions in total")

    tag = "quick" if QUICK else "full"
    out_file = os.path.join(res_dir, f"aim2_{dataset}_{tag}_{VERSION}.csv")
    rows = []
    t0 = time.time()
    done = 0
    for c_i, (group, level, schedule, n_people, n_trials, gen, b, reps) in enumerate(conds, 1):
        persons = groups[group]
        store = {}
        for _ in range(reps):
            r = cs.run_rep(persons, k, n_people, n_trials, schedule, gen, b, level, rng)
            for m, v in r.items():
                store.setdefault(m, []).append(v)
        for m, lst in store.items():
            x = pd.DataFrame(lst)
            rows.append({
                "dataset": dataset, "age_group": group, "level": level, "schedule": schedule,
                "n_people": n_people, "n_trials": n_trials, "generator": gen, "effect": b,
                "method": m, "reps": reps, "valid_reps": int(x["p"].notna().sum()),
                "rejection_rate": (x["p"] < 0.05).mean(),
                "mean_est": x["est"].mean(),
                "mean_truth_label": x["truth_label"].mean(),
                "mean_truth_ref": x["truth_ref"].mean(),
                "bias_vs_label": (x["est"] - x["truth_label"]).mean(),
                "bias_vs_ref": (x["est"] - x["truth_ref"]).mean(),
                "rel_bias_vs_ref_pct": 100 * ((x["est"] - x["truth_ref"]) / x["truth_ref"]).mean()
                                       if b > 0 else np.nan,
                "coverage_label": pd.to_numeric(x["cover_label"], errors="coerce").mean(),
                "coverage_ref": pd.to_numeric(x["cover_ref"], errors="coerce").mean(),
                # Monte Carlo standard errors (Morris et al., 2019)
                "mcse_rejection": mcse_prop((x["p"] < 0.05)[x["p"].notna()]),
                "mcse_rel_bias_pct": (100 * ((x["est"] - x["truth_ref"]) / x["truth_ref"])).std()
                                     / np.sqrt(x["est"].notna().sum()) if b > 0 else np.nan,
                "mcse_coverage_ref": mcse_prop(pd.to_numeric(x["cover_ref"], errors="coerce").dropna()),
            })
        done += reps
        el = time.time() - t0
        eta = el / done * (total_reps - done) / 60
        print(f"{dataset} {c_i}/{len(conds)} {group} L{level} {schedule} N={n_people} "
              f"T={n_trials} {gen} b={b}: {el / 60:.1f} min elapsed, about {eta:.0f} min left")
        if c_i % 10 == 0 or c_i == len(conds):
            pd.DataFrame(rows).to_csv(out_file, index=False)

    out = pd.DataFrame(rows)
    print(f"\n[{dataset}] Largest Monte Carlo SE across conditions and methods:")
    print(f"  false-positive rate {out.loc[out.generator == 'null', 'mcse_rejection'].max():.4f}")
    print(f"  power               {out.loc[out.generator != 'null', 'mcse_rejection'].max():.4f}")
    print(f"  relative bias (%)   {out['mcse_rel_bias_pct'].max():.2f}")
    print(f"  coverage            {out['mcse_coverage_ref'].max():.4f}")
    print(f"  repetitions without a test result: {(out.reps - out.valid_reps).sum()} "
          f"of {out.reps.sum()} (max per condition {(out.reps - out.valid_reps).max()})")
    pd.set_option("display.width", 220)
    idx = ["age_group", "n_people", "level", "schedule", "n_trials"]

    print(f"\n[{dataset}] 1. False-positive rate under the null (should be about 0.05):")
    print(out[out.generator == "null"].pivot_table(index=idx, columns="method",
          values="rejection_rate").round(3).to_string())
    for gen, b in [(g, 0.1) for g in GENS]:
        print(f"\n[{dataset}] 2. Power, {gen}, effect {b}:")
        sub = out[(out.generator == gen) & (out.effect == b)]
        print(sub.pivot_table(index=idx, columns="method", values="rejection_rate").round(3).to_string())
    sub = out[(out.generator == "G1") & (out.effect == 0.1) & out.method.str.startswith("bin")]
    print(f"\n[{dataset}] 3. Relative bias vs true electrical-systole contrast, G1 effect 0.1 (%):")
    print(sub.pivot_table(index=idx, columns="method", values="rel_bias_vs_ref_pct").round(1).to_string())
    print(f"\n[{dataset}] 4. CI coverage of the true contrast, G1 effect 0.1:")
    print(sub.pivot_table(index=idx, columns="method", values="coverage_ref").round(3).to_string())