"""Figures 1 to 3 and S1, S3 from the saved results."""
import traceback
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import crm_io as io

MAKE = ["1", "2", "3", "S1", "S3"]   # which figures to make
SIM_VERSION = "v4"
DATASETS = ["autonomic-aging"]
DS_LABEL = {"autonomic-aging": "Autonomic Aging"}
D1_MS, D4_FRACTION, GAP_MS = 300.0, 0.20, 50.0
K_D3 = {"autonomic-aging": 0.38}   # fallback; the median leave-one-out k_used of aim1c_person_<ds>.csv wins
SEX_LABEL = {0: "male", 1: "female", 0.0: "male", 1.0: "female",
             "M": "male", "F": "female", "m": "male", "f": "female"}

# Okabe-Ito colours (colour-blind safe), fixed order
C = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
     "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
# Age groups: sequential blue, light (young) to dark (older)
AGE_COL = {"Young 18-29": "#9ecae1", "Middle 30-54": "#4292c6", "Older 55-92": "#08306b"}
AGE_ORDER = {"autonomic-aging": ["Young 18-29", "Middle 30-54", "Older 55-92"]}
DEF_COL = {"D1": C["orange"], "D2": C["black"], "D3": C["sky"], "D4": C["red"], "D5": C["green"]}

KEEP_NULL = dict(keep_default_na=False, na_values=[""])   # keep the word "null" (no-effect condition) as text

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "savefig.dpi": 300})
io.FIGURES.mkdir(parents=True, exist_ok=True)
for _ds in DATASETS:
    try:
        K_D3[_ds] = float(pd.read_csv(io.RESULTS / f"aim1c_person_{_ds}.csv")["k_used"].median())
    except Exception:
        print(f"k_used not found for {_ds}, using {K_D3[_ds]}")


def save(fig, name):
    fig.savefig(io.FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png")


def panel(ax, letter, y=1.06, x=-0.14, box=False):
    kw = dict(bbox=dict(boxstyle="round,pad=0.3", fc="0.9", ec="none")) if box else {}
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", **kw)


def person_table(ds):
    """Clean people: id, age_group, sex, mean_hr, median R-to-T-end (ms)."""
    per = pd.read_csv(io.RESULTS / f"aim1_person_{ds}_clean.csv")
    per["id"] = per[io.find_col(per, io.ID_COLS, "person id")].map(lambda x: io.norm_id(x, ds))
    ex = pd.read_csv(io.RESULTS / f"aim1_exclusions_{ds}.csv", dtype={"id": str})
    ex["id"] = ex["id"].map(lambda x: io.norm_id(x, ds))
    d = per.drop(columns=[c for c in ["mean_hr"] if c in per.columns and "mean_hr" in ex.columns])
    d = d.merge(ex[["id", "mean_hr", "median_rt_ms"]], on="id", how="inner")
    d["sex"] = d["sex"].map(lambda s: SEX_LABEL.get(s, s))
    return d


# ---------------------------------------------------------------- Figure 1
def fig1_simulated_signals():
    """Simulated ECG for the Figure 1 schematic (fixed seed, so the figure is reproducible).
    P, QRS and T waves, RR about 0.98 s."""
    fs, dur = 250, 60.0
    t = np.arange(int(dur * fs)) / fs
    rng = np.random.default_rng(3)
    r = [0.5]
    while r[-1] < dur - 2:
        r.append(r[-1] + 0.98 + 0.05 * np.sin(2 * np.pi * r[-1] / 4.2))
    r = np.array(r)
    ecg = np.zeros_like(t)
    for rp in r:
        sl = slice(int((rp - 0.4) * fs), int((rp + 0.6) * fs))
        tt = t[sl]
        ecg[sl] += (0.12 * np.exp(-0.5 * ((tt - (rp - 0.16)) / 0.025) ** 2)
                    - 0.1 * np.exp(-0.5 * ((tt - (rp - 0.03)) / 0.008) ** 2)
                    + 1.0 * np.exp(-0.5 * ((tt - rp) / 0.01) ** 2)
                    - 0.15 * np.exp(-0.5 * ((tt - (rp + 0.03)) / 0.01) ** 2)
                    + 0.25 * np.exp(-0.5 * ((tt - (rp + 0.29)) / 0.045) ** 2))
    ecg += 0.01 * rng.standard_normal(len(t))
    tend = r[:-1] + 0.37 + 0.005 * rng.standard_normal(len(r) - 1)
    beats = pd.DataFrame({"r": r[:-1], "r_next": r[1:], "tend": tend, "ok": True})
    return dict(fs=fs, dur=dur, beats=beats, ecg=ecg)


def figure1():
    from scipy.signal import butter, filtfilt
    from matplotlib.patches import Patch
    ds = "autonomic-aging"
    FS_TXT, LW = 11, 2.2
    SIM = True
    sm = fig1_simulated_signals()
    beats, fs, dur = sm["beats"], sm["fs"], sm["dur"]
    sig = {"ECG": sm["ecg"]}
    start = 5.0
    bb, aa = butter(2, [0.5 / (fs / 2), 30 / (fs / 2)], btype="band")
    ecg = filtfilt(bb, aa, np.nan_to_num(sig["ECG"], nan=np.nanmedian(sig["ECG"])))
    ok = beats[beats.ok]
    rr_mean, rt_med = (ok.r_next - ok.r).mean(), (ok.tend - ok.r).median()

    b = ok[ok.r >= start].iloc[1]
    t0, t1 = b.r - 0.25, b.r_next + 0.15
    i0, i1 = int(t0 * fs), int(t1 * fs)
    tt = (np.arange(i0, i1) / fs - b.r) * 1000
    y = ecg[i0:i1]
    rr = (b.r_next - b.r) * 1000
    tend = (b.tend - b.r) * 1000
    ends = {"D1": D1_MS, "D2": tend, "D3": K_D3[ds] * rr, "D4": D4_FRACTION * rr_mean * 1000,
            "D5": rt_med * 1000}
    labels = {"D1": "D1  Fixed 300 ms", "D2": "D2  R to T-end, each beat",
              "D3": "D3  k \u00d7 RR" if SIM else f"D3  k \u00d7 RR (k = {K_D3[ds]:.3f})", "D4": "D4  20% of mean RR",
              "D5": "D5  Median R to T-end"}
    xl = (tt[0], tt[-1])

    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.85, 1.35, 0.45, 0.95], hspace=0.12,
                          left=0.33, right=0.97, top=0.95, bottom=0.1)
    axE = fig.add_subplot(gs[0])
    axD = fig.add_subplot(gs[1], sharex=axE)
    axB = fig.add_subplot(gs[3], sharex=axE)

    def marks(ax, lab=False):
        for xv, txt, ls in [(0, "R", "-"), (tend, "T-end", "--"), (rr, "next R", "-")]:
            ax.axvline(xv, color="0.55", lw=1.0, ls=ls, zorder=0)
            if lab:
                ax.text(xv, 1.02, txt, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=FS_TXT, color="black")

    # A: ECG beat
    axE.plot(tt, y, color="0.1", lw=1.6)
    marks(axE, lab=True)
    axE.set_xlim(*xl)
    axE.axis("off")
    axE.text(-0.46, 1.0, "A", transform=axE.transAxes, fontsize=16, fontweight="bold", va="bottom")
    axE.text(-0.39, 1.0, "Systole", transform=axE.transAxes, fontsize=13, fontweight="bold", va="bottom")

    # A: systole definitions as rows
    for j, d in enumerate(ends):
        e = ends[d]
        axD.plot([0, e], [j, j], color="0.55", lw=1.8, solid_capstyle="butt", zorder=2)
        axD.plot(e, j, "o", ms=11, mfc=DEF_COL[d], mec="white", mew=1.2, zorder=3)
        if not SIM:
            axD.text(e + 35, j, f"{e:.0f} ms", va="center", fontsize=FS_TXT, color="black",
                 bbox=dict(fc="white", ec="none", pad=0.5))
        axD.text(xl[0] - 25, j, labels[d], ha="right", va="center", fontsize=FS_TXT)
    marks(axD)
    axD.set_ylim(len(ends) - 0.4, -0.6)
    axD.axis("off")

    # B: diastole windows
    s = ends["D1"]
    rows = [("After-systole", s, rr), ("After-systole + 50 ms", s + GAP_MS, rr),
            ("End-of-cycle", rr - s, rr)]
    for j, (lab, a0, e) in enumerate(rows):
        axB.plot([0, s], [j, j], color="0.45", lw=3.0, solid_capstyle="butt")
        axB.plot([a0, e], [j, j], color="0.25", lw=4.5, solid_capstyle="butt")
        for xv in (a0, e):
            axB.plot([xv, xv], [j - 0.2, j + 0.2], color="0.25", lw=1.8)
        axB.text(xl[0] - 25, j, lab, ha="right", va="center", fontsize=FS_TXT)
    axB.annotate("50 ms gap", xy=(s + GAP_MS / 2, 1), xytext=(s + GAP_MS + 30, 1.55),
                 fontsize=FS_TXT - 0.5, color="black", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", lw=1.0, color="0.2", shrinkA=2, shrinkB=0))
    marks(axB)
    axB.set_ylim(2.6, -0.6)
    axB.set_yticks([])
    for sp in ["left"]:
        axB.spines[sp].set_visible(False)
    axB.set_xlabel("Time from R-peak (ms)", fontsize=FS_TXT)
    axB.tick_params(labelsize=FS_TXT - 0.5)
    axB.legend(handles=[Line2D([], [], color="0.45", lw=3, label="Systole (D1)"),
                        Line2D([], [], color="0.25", lw=4.5, label="Diastole window")],
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=FS_TXT - 0.5,
               handlelength=1.2, borderaxespad=0.2)
    axB.text(-0.46, 1.08, "B", transform=axB.transAxes, fontsize=16, fontweight="bold", va="bottom")
    axB.text(-0.39, 1.08, "Diastole", transform=axB.transAxes, fontsize=13, fontweight="bold", va="bottom")

    save(fig, "fig1_methods")


# ---------------------------------------------------------------- Figure 2 (real data)
def figure2():
    """A: median R-to-T-end against heart rate, with the D1, D3 and D4 rules.
    B: end of systole minus T-wave end per person, by definition and age group."""
    ds = "autonomic-aging"
    groups = AGE_ORDER[ds]
    FS = 17
    rng = np.random.default_rng(1)
    with plt.rc_context({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw=dict(width_ratios=[1, 1.05]))

        # A
        d = person_table(ds)
        for g in groups:
            for sex, mk in [("male", "o"), ("female", "^")]:
                q = d[(d.age_group == g) & (d.sex == sex)]
                a.scatter(q.mean_hr, q.median_rt_ms, s=16, marker=mk, color=AGE_COL[g], alpha=0.75, lw=0)
        hr = np.linspace(38, 108, 200)
        rr = 60000 / hr
        a.plot(hr, np.full_like(hr, D1_MS), color="black", lw=2)
        a.plot(hr, K_D3[ds] * rr, color="black", lw=2, ls="--")
        a.plot(hr, D4_FRACTION * rr, color="black", lw=2, ls=":")
        for yv, t in [(D1_MS, "D1"), (K_D3[ds] * 60000 / 108, "D3"), (D4_FRACTION * 60000 / 108, "D4")]:
            a.text(109.5, yv, t, va="center", ha="left", fontsize=FS - 1, fontweight="bold")
        a.set_xlim(35, 117)
        a.set_ylim(100, 520)
        a.set_xlabel("Mean heart rate (bpm)")
        a.set_ylabel("Median R to T-wave end (ms)")
        n = d.age_group.value_counts()
        h_age = [Line2D([], [], marker="o", ls="", ms=8, color=AGE_COL[g], label=f"{g} (n = {n.get(g, 0)})")
                 for g in groups]
        h_sex = [Line2D([], [], marker="o", ls="", ms=8, mfc="none", color="0.3", label="Men"),
                 Line2D([], [], marker="^", ls="", ms=8, mfc="none", color="0.3", label="Women")]
        a.add_artist(a.legend(handles=h_age, frameon=False, fontsize=FS - 2, loc="upper right",
                              handletextpad=0.2))
        a.legend(handles=h_sex, frameon=False, fontsize=FS - 2, loc="upper right", bbox_to_anchor=(1, 0.8),
                 handletextpad=0.2)
        a.set_title("A", loc="left", fontweight="bold", fontsize=FS + 4)

        # B
        p = pd.read_csv(io.RESULTS / f"aim1c_person_{ds}.csv")
        defs = ["D1", "D3", "D4"]
        lab = {"D1": "D1\nfixed 300 ms", "D3": "D3\nk \u00d7 RR", "D4": "D4\n20% of RR"}
        b.axhline(0, color="black", lw=1)
        for i, dfn in enumerate(defs):
            for j, g in enumerate(groups):
                y = p[(p.definition == dfn) & (p.age_group == g)].end_minus_tend_ms.dropna().to_numpy()
                x = i + (j - 1) * 0.26
                b.scatter(x + rng.uniform(-0.09, 0.09, len(y)), y, s=7, color=AGE_COL[g], alpha=0.55, lw=0)
                b.boxplot(y, positions=[x], widths=0.2, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor="none", edgecolor="black", lw=1.4),
                          medianprops=dict(color="black", lw=2.5),
                          whiskerprops=dict(color="black", lw=1.2), capprops=dict(color="black", lw=1.2))
        b.set_xticks(range(3))
        b.set_xticklabels([lab[k] for k in defs])
        b.set_xlim(-0.6, 2.6)
        b.set_ylim(-245, 245)
        b.set_ylabel("End of systole minus T-wave end (ms)")
        b.text(-0.58, 238, "Positive: systole ends after the T-wave end", fontsize=FS - 2, va="top")
        b.text(-0.58, -238, "Negative: systole ends before the T-wave end", fontsize=FS - 2, va="bottom")
        b.set_title("B", loc="left", fontweight="bold", fontsize=FS + 4)
        fig.tight_layout()
        save(fig, "fig2_real_data")


# ---------------------------------------------------------------- Figure 3 (simulations)
def figure3():
    """One row per method. A: false-positive rate; B: power by effect shape (heatmap);
    C: relative bias of the two-bin estimate for the step effect. 20 people per study, effect 0.1."""
    ds = "autonomic-aging"
    d = pd.read_csv(io.RESULTS / f"aim2_{ds}_full_{SIM_VERSION}.csv", **KEEP_NULL)
    d["effect"] = pd.to_numeric(d["effect"])
    d = d[d.n_people == 20]
    M = ["bin_D1", "bin_D2", "bin_D3", "bin_D4", "harm_2stage", "harm_pooled"]
    S = {"bin_D1": "D1  fixed 300 ms", "bin_D2": "D2  T-wave end", "bin_D3": "D3  k \u00d7 RR",
         "bin_D4": "D4  20% of RR", "harm_2stage": "Harmonic, two-stage", "harm_pooled": "Harmonic, pooled"}
    PROBLEM = "#C0392B"   # red marks results that fail
    FS = 17
    Y = np.arange(len(M))[::-1]
    with plt.rc_context({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS}):
        fig, ax = plt.subplots(1, 3, figsize=(16.5, 6.2), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.7, 1]))

        # A: false positives (dot = mean, grey line = range across conditions)
        n = d[d.effect == 0]
        for y, m in zip(Y, M):
            r = n[n.method == m].rejection_rate
            c = PROBLEM if m == "harm_pooled" else "black"
            ax[0].plot([r.min(), r.max()], [y, y], color="0.75", lw=3, solid_capstyle="round")
            ax[0].plot(r.mean(), y, "o", color=c, ms=8)
            ax[0].text(r.max() + 0.001, y, f"{r.mean():.3f}", ha="left", va="center", fontsize=FS - 1, color=c)
        ax[0].axvline(0.05, color="0.4", ls="--", lw=1)
        ax[0].set_yticks(Y)
        ax[0].set_yticklabels([S[m] for m in M])
        ax[0].tick_params(axis="y", length=0)
        ax[0].set_xlim(0.035, 0.075)
        ax[0].set_xticks([0.04, 0.05, 0.06, 0.07])
        ax[0].set_xlabel("False-positive rate (target 0.05)")

        # B: power heatmap; bold = best among methods that keep the nominal false-positive rate
        e = d[d.effect == 0.1]
        gens = ["G1", "G2", "G3", "G3n"]
        gl = ["Step in\nsystole", "Smooth\nwave", "Bump at\n250 ms", "Narrow bump\nat 200 ms"]
        P = np.array([[e[(e.generator == g) & (e.method == m)].rejection_rate.mean() for g in gens] for m in M])
        ax[1].imshow(P, cmap="Blues", vmin=0, vmax=0.9, aspect="auto", extent=(-0.5, 3.5, -0.5, len(M) - 0.5))
        valid = P[[i for i, m in enumerate(M) if m != "harm_pooled"]]
        for i, m in enumerate(M):
            for j in range(4):
                v = P[i, j]
                best = m != "harm_pooled" and np.isclose(v, valid[:, j].max(), atol=0.005)
                ax[1].text(j, Y[i], f"{v:.2f}", ha="center", va="center", fontsize=FS,
                           color="white" if v > 0.5 else "black", fontweight="bold" if best else "normal")
        ax[1].set_xticks(range(4))
        ax[1].set_xticklabels(gl, fontsize=FS - 1)
        ax[1].tick_params(axis="both", length=0)
        ax[1].set_xlabel("Power by shape of the true effect")
        for sp in ax[1].spines.values():
            sp.set_visible(False)

        # C: relative bias, step effect (two-bin only)
        g1 = e[e.generator == "G1"]
        for y, m in zip(Y, M):
            if m.startswith("harm"):
                ax[2].text(-10, y, "not applicable", va="center", ha="center", color="0.5", fontsize=FS - 1)
                continue
            v = g1[g1.method == m].rel_bias_vs_ref_pct.mean()
            c = PROBLEM if m == "bin_D4" else "black"
            ax[2].plot([0, v], [y, y], color="0.75", lw=3, solid_capstyle="round")
            ax[2].plot(v, y, "o", color=c, ms=8)
            ax[2].text(v - 0.9, y, f"{v:.1f}%", ha="right", va="center", fontsize=FS - 1)
        ax[2].axvline(0, color="0.4", lw=1)
        ax[2].set_xlim(-22, 1.5)
        ax[2].set_xlabel("Relative bias, step effect (%)\n(negative = underestimated)")
        ax[2].tick_params(axis="y", length=0)

        for a_, t in zip(ax, ["False positives", "Power", "Relative bias"]):
            a_.set_title(t, loc="center", fontsize=FS + 1, fontweight="bold", pad=12)
            a_.tick_params(axis="x", pad=8)
            a_.xaxis.labelpad = 14
        for a_ in (ax[0], ax[2]):
            a_.spines[["top", "right", "left"]].set_visible(False)
        fig.subplots_adjust(left=0.17, right=0.99, top=0.88, bottom=0.30, wspace=0.12)
        # panel letters, bold, at the top left of each panel
        for a_, letter in zip(ax, "ABC"):
            bb = a_.get_position()
            x = 0.01 if letter == "A" else bb.x0 - 0.01
            fig.text(x, bb.y1 + 0.035, letter, fontsize=FS + 5, fontweight="bold", va="bottom", ha="left")
        save(fig, "fig3_simulations")


# ---------------------------------------------------------------- Figure S1
def figureS1():
    P = pd.read_csv(io.RESULTS / "aim1d_tend_methods_person.csv")
    nd = len(DATASETS)
    fig, axes = plt.subplots(1, nd + 1, figsize=(2.4 * (nd + 1) + 0.6, 2.7))
    for ax, ds, letter in zip(axes[:nd], DATASETS, "AB"):
        g = P[P.dataset == ds]
        m = (g.rt_trap_ms + g.rt_dwt_ms) / 2
        dd = g.rt_trap_ms - g.rt_dwt_ms
        md, sd = dd.mean(), dd.std()
        cols = g.age_group.map(AGE_COL).fillna("0.5")
        ax.scatter(m, dd, s=10, c=cols, edgecolor="white", linewidth=0.3)
        ax.axhline(0, color="0.7", lw=0.6)
        ax.axhline(md, color="0.2", lw=1)
        for lim in [md - 1.96 * sd, md + 1.96 * sd]:
            ax.axhline(lim, color="0.2", lw=0.8, ls="--")
        ax.text(1.0, md, f" {md:.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5)
        ax.set_title(f"{DS_LABEL[ds]} (n = {len(g)})", loc="left")
        ax.set_xlabel("Mean of the two methods (ms)")
        panel(ax, letter)
    axes[0].set_ylabel("Trapezium minus wavelet (ms)")

    ax = axes[nd]
    b = pd.read_csv(io.RESULTS / "aim4_bp_person_autonomic-aging.csv")
    b = b[b.n_bp >= 50]
    for gname in AGE_ORDER["autonomic-aging"]:
        s = b[b.age_group == gname]
        ax.scatter(s.eject_ms, s.bp_rt_ms, s=7, color=AGE_COL[gname], edgecolor="white", linewidth=0.2,
                   alpha=0.7, label=gname)
    r = np.corrcoef(b.eject_ms, b.bp_rt_ms)[0, 1]
    ax.set_title(f"Autonomic Aging (n = {len(b)}, r = {r:.2f})", loc="left")
    ax.set_xlabel("Ejection time, foot to notch (ms)")
    ax.set_ylabel("R to T-wave end (ms)")
    ax.legend(loc="best", fontsize=6, markerscale=1.5, framealpha=0.8, frameon=True, edgecolor="none")
    panel(ax, "ABC"[nd])
    fig.tight_layout()
    save(fig, "figS1_validation")



# ---------------------------------------------------------------- Figure S3 (power against trials)
def figureS3():
    """Power against trials per person for each effect shape (20 people per study, effect 0.1),
    averaged over age groups, stimulus schedules and simulation levels."""
    ds = "autonomic-aging"
    d = pd.read_csv(io.RESULTS / f"aim2_{ds}_full_{SIM_VERSION}.csv", **KEEP_NULL)
    d["effect"] = pd.to_numeric(d["effect"])
    e = d[(d.n_people == 20) & (d.effect == 0.1)]
    M = {"bin_D2": ("D2  T-wave end", "black", "-"), "bin_D1": ("D1  fixed 300 ms", "0.55", "-"),
         "bin_D3": ("D3  k \u00d7 RR", "0.55", "--"), "bin_D4": ("D4  20% of RR", "#C0392B", "-"),
         "harm_2stage": ("Harmonic, two-stage", "#2171b5", "-"),
         "harm_pooled": ("Harmonic, pooled", "#2171b5", "--")}
    gens = [("G1", "Step in systole"), ("G2", "Smooth wave"), ("G3", "Bump at 250 ms"),
            ("G3n", "Narrow bump at 200 ms")]
    TR = [50, 100, 200, 400]
    FS = 17
    with plt.rc_context({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS}):
        fig, axes = plt.subplots(1, 4, figsize=(18, 5.6), sharey=True)
        for ax, (g, title), letter in zip(axes, gens, "ABCD"):
            pw = e[e.generator == g].groupby(["method", "n_trials"]).rejection_rate.mean()
            for m, (lab, col, ls) in M.items():
                s = pw.loc[m].reindex(TR)
                ax.plot(range(4), s.values, color=col, ls=ls, lw=2.4, marker="o", ms=6, label=lab)
            ax.axhline(0.05, color="0.6", ls=":", lw=1)
            ax.set_xticks(range(4))
            ax.set_xticklabels(TR)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Trials per person", labelpad=10)
            ax.set_title(title, fontsize=FS + 1, fontweight="bold", pad=12)
            ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=FS + 5, fontweight="bold")
        axes[0].set_ylabel("Power")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=FS - 2, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        save(fig, "figS3_power_trials")


for k, f in {"1": figure1, "2": figure2, "3": figure3, "S1": figureS1, "S3": figureS3}.items():
    if k in MAKE:
        try:
            f()
        except Exception:
            print(f"Figure {k} failed:")
            traceback.print_exc()