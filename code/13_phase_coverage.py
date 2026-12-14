"""Coverage of the cardiac cycle by stimulus onsets under both schedules (Figure S2)."""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import crm_io as io
import crm_sim as cs

base = str(io.BASE / "data")

# ---------------- settings ----------------
DATASET = "autonomic-aging"
SCHEDULES = ["random", "isi"]
N_TRIALS = 400          # onsets per person (largest trial number in the simulations)
N_BINS = 10
SEED = 2027
# ------------------------------------------

rng = np.random.default_rng(SEED)
res_dir = str(io.RESULTS)
fig_dir = str(io.FIGURES)

info = pd.read_csv(os.path.join(base, "raw", DATASET, "subject-info.csv"))
aa_age = {f"{int(i):04d}": a for i, a in zip(info["ID"], info["Age_group"])}
GROUPS = ["Young 18-29", "Middle 30-54", "Older 55-92"]


def age_group_of(rid):
    band = aa_age.get(rid, np.nan)
    if np.isnan(band):
        return None
    return GROUPS[0] if band <= 3 else (GROUPS[1] if band <= 8 else GROUPS[2])


def resultant_length(phase):
    """Mean resultant length of phases in cycles (0 to 1)."""
    return float(np.abs(np.mean(np.exp(2j * np.pi * phase))))


# Same people as the simulations: at least 200 valid beats
groups = {}
for f in sorted(glob.glob(os.path.join(base, "derived", DATASET, "*_beats.csv"))):
    rid = os.path.basename(f).replace("_beats.csv", "")
    g = age_group_of(rid)
    if g is None:
        continue
    p = cs.prepare_person(pd.read_csv(f))
    if len(p["vidx"]) >= 200:
        groups.setdefault(g, []).append(p)

edges = np.linspace(0, 1, N_BINS + 1)
rows, hist = [], {}
for schedule in SCHEDULES:
    for g in GROUPS:
        pooled, r_person = [], []
        for p in groups.get(g, []):
            ci, lat = cs.place_stimuli(p, N_TRIALS, schedule, rng)
            if len(ci) < 20:
                continue
            ph = lat / p["rr"][ci]          # phase in cycles, 0 to 1
            pooled.append(ph)
            r_person.append(resultant_length(ph))
        if not pooled:
            continue
        ph = np.concatenate(pooled)
        share = np.histogram(ph, edges)[0] / len(ph)
        hist[(schedule, g)] = share
        rows.append({"schedule": schedule, "age_group": g, "n_people": len(pooled),
                     "n_onsets": len(ph),
                     "max_dev_from_0.10": float(np.max(np.abs(share - 1 / N_BINS))),
                     "R_pooled": resultant_length(ph),
                     "R_person_median": float(np.median(r_person)),
                     "R_person_max": float(np.max(r_person)),
                     **{f"bin{i + 1}": s for i, s in enumerate(share)}})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(res_dir, f"phase_coverage_{DATASET}.csv"), index=False)
pd.set_option("display.width", 200)
print(f"Phase coverage, {N_TRIALS} onsets per person, {N_BINS} bins (even share = 0.10)")
print(out[["schedule", "age_group", "n_people", "n_onsets", "max_dev_from_0.10",
           "R_pooled", "R_person_median", "R_person_max"]].round(4).to_string(index=False))
print("\nFor reference, R for 400 truly random phases is about 0.04 on average.")

# Figure: share of onsets per phase bin, one panel per schedule
FS = 11
plt.rcParams.update({"font.size": FS, "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black"})
styles = {GROUPS[0]: ("black", "-"), GROUPS[1]: ("0.45", "--"), GROUPS[2]: ("black", ":")}
titles = {"random": "A  Random onsets", "isi": "B  1 to 2 s intervals"}
centres = (edges[:-1] + edges[1:]) / 2
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True, squeeze=False)
for ax, schedule in zip(axes[0], SCHEDULES):
    ax.axhline(1 / N_BINS, color="0.75", lw=1, zorder=0)
    for g in GROUPS:
        if (schedule, g) in hist:
            c, ls = styles[g]
            ax.plot(centres, hist[(schedule, g)], color=c, ls=ls, lw=2, marker="o", ms=4,
                    label=g)
    ax.set_title(titles[schedule], loc="left", fontsize=FS)
    ax.set_xlabel("Cardiac phase (share of cycle)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.15)
    ax.spines[["top", "right"]].set_visible(False)
axes[0][0].set_ylabel("Share of onsets")
axes[0][1].legend(frameon=False, fontsize=FS - 1, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "figS2_phase_coverage.png"), dpi=300)
print(f"\nSaved {os.path.join(fig_dir, 'figS2_phase_coverage.png')}")