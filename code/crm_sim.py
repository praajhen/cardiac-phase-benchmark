"""Simulation functions: stimulus placement, true effects, timing errors and the statistical models."""
import numpy as np
from scipy import stats
from scipy.signal import lfilter

PHI0 = 2 * np.pi * 0.15   # G2 peak position in the cycle
BUFFER_MS = 50            # gap between systole and diastole bins
FIXED_MS = 300            # D1 fixed window
P_MISS = 0.03             # level 2: share of missed R-peaks
TEND_SD = 10.0            # level 2: beat-to-beat T-end jitter (ms)
TEND_PERSON_SD = 14.0     # level 2: person-level T-end offset (ms), from the lead comparison
D4_FRACTION = 0.20        # D4: systole = first 20% of the person's mean cycle (Scientific Reports 2026)
AR_RHO = 0.3              # level 2: trial-to-trial noise correlation
SD_PERSON = 0.5           # person offset SD (trial noise SD = 1)
SD_EFFECT_VAR = 0.3       # level 2: between-person variation in effect size


def prepare_person(b):
    """Arrays from one person's beat table."""
    r = b["r_time_s"].to_numpy() * 1000
    rr = b["rr_ms"].to_numpy()
    rt = b["rt_ms"].to_numpy()
    valid = b["valid"].to_numpy(bool) & ~np.isnan(rr) & ~np.isnan(rt)
    vidx = np.flatnonzero(valid)
    return {"r": r, "rr": rr, "rt": rt, "valid": valid,
            "vidx": vidx, "cw": np.cumsum(rr[vidx]),
            "rr_mean": float(np.mean(rr[vidx])),      # D4: person mean RR
            "rt_med": float(np.median(rt[vidx]))}     # D5: person median R-to-T-end


def place_stimuli(p, n, schedule, rng):
    """Stimulus onsets: cycle index and latency after the R-peak (ms)."""
    if schedule == "random":  # uniform in time over valid cycles
        u = rng.uniform(0, p["cw"][-1], n)
        j = np.minimum(np.searchsorted(p["cw"], u, side="right"), len(p["vidx"]) - 1)
        ci = p["vidx"][j]
        lat = u - (p["cw"][j] - p["rr"][ci])
        return ci, lat
    # "isi": onsets 1-2 s apart, as in a typical EEG experiment
    r = p["r"]
    total = int(n * 1.6) + 10
    start_max = r[-1] - total * 1500
    start = rng.uniform(r[0], start_max) if start_max > r[0] else r[0]
    times = start + np.cumsum(rng.uniform(1000, 2000, total))
    times = times[times < r[-1]]
    ci = np.searchsorted(r, times, side="right") - 1
    keep = ci >= 0
    ci, times = ci[keep], times[keep]
    keep = p["valid"][ci]
    ci, times = ci[keep][:n], times[keep][:n]
    lat = times - r[ci]
    keep = lat < p["rr"][ci]
    return ci[keep], lat[keep]


def true_effect(gen, b, lat, rr, rt):
    if gen == "null" or b == 0:
        return np.zeros_like(lat)
    if gen == "G1":   # step: larger in electrical systole (R to T-end)
        return b * (lat < rt)
    if gen == "G2":   # smooth cosine over the cycle
        return b * np.cos(2 * np.pi * lat / rr - PHI0)
    if gen == "G3":   # broad bump at a fixed delay
        return b * np.exp(-0.5 * ((lat - 250) / 75) ** 2)
    if gen == "G3n":  # narrow bump at a fixed delay, fully inside 0-300 ms
        return b * np.exp(-0.5 * ((lat - 200) / 40) ** 2)
    raise ValueError(gen)


def analysis_view(p, ci, lat, level, rng):
    """Timing as the analyst would measure it (level 2 adds errors)."""
    rr_a, rt_a, lat_a = p["rr"][ci].copy(), p["rt"][ci].copy(), lat.copy()
    person_offset = 0.0
    if level == 2:
        prev = np.maximum(ci - 1, 0)
        rr_prev, rt_prev = p["rr"][prev], p["rt"][prev]
        miss = (ci > 0) & (rng.random(len(ci)) < P_MISS) & ~np.isnan(rr_prev) & ~np.isnan(rt_prev)
        lat_a[miss] += rr_prev[miss]   # R-peak missed: timed from the previous one
        rr_a[miss] += rr_prev[miss]
        rt_a[miss] = rt_prev[miss]
        person_offset = rng.normal(0, TEND_PERSON_SD)
        rt_a = rt_a + rng.normal(0, TEND_SD, len(ci)) + person_offset
    return lat_a, rr_a, rt_a, person_offset


def trial_noise(n, level, rng):
    e = rng.normal(0, 1, n)
    if level == 1:
        return e
    return lfilter([np.sqrt(1 - AR_RHO ** 2)], [1, -AR_RHO], e)


def two_bin(y, lat, s):
    sys_ = lat < s
    dia = lat >= s + BUFFER_MS
    if sys_.sum() < 5 or dia.sum() < 5:
        return np.nan
    return y[sys_].mean() - y[dia].mean()


def two_bin_endeq(y, lat, s, rr):
    """Diastole = a window as long as systole, at the end of the cycle (Al et al., 2020)."""
    sys_ = lat < s
    dia = (lat >= rr - s) & (lat >= s)
    if sys_.sum() < 5 or dia.sum() < 5:
        return np.nan
    return y[sys_].mean() - y[dia].mean()


def harmonic_betas(y, phi):
    X = np.column_stack([np.ones_like(phi), np.sin(phi), np.cos(phi)])
    return np.linalg.lstsq(X, y, rcond=None)[0][1:]


def ttest_group(d):
    d = d[~np.isnan(d)]
    if len(d) < 3:
        return np.nan, np.nan, np.nan, np.nan
    m, se, df = d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d) - 1
    p = 2 * stats.t.sf(abs(m / se), df)
    h = stats.t.ppf(0.975, df) * se
    return m, p, m - h, m + h


def hotelling(B):
    n = len(B)
    if n < 4:
        return np.nan, np.nan
    m = B.mean(0)
    S = np.cov(B, rowvar=False)
    T2 = n * m @ np.linalg.solve(S, m)
    F = (n - 2) / (2 * (n - 1)) * T2
    return float(np.hypot(*m)), float(stats.f.sf(F, 2, n - 2))


def pooled_fe(ys, phis):
    """Person-centred pooled sine/cosine model.
    Standard errors: leave-one-person-out jackknife (CR3), better with few people."""
    Xs, Ys = [], []
    for y, phi in zip(ys, phis):
        X = np.column_stack([np.sin(phi), np.cos(phi)])
        Xs.append(X - X.mean(0))
        Ys.append(y - y.mean())
    X, Y = np.vstack(Xs), np.concatenate(Ys)
    XtX, XtY = X.T @ X, X.T @ Y
    beta = np.linalg.solve(XtX, XtY)
    G = len(Xs)
    loo = [np.linalg.solve(XtX - Xg.T @ Xg, XtY - Xg.T @ Yg) for Xg, Yg in zip(Xs, Ys)]
    D = np.array(loo) - beta
    V = (G - 1) / G * D.T @ D
    F = beta @ np.linalg.solve(V, beta) / 2
    return float(np.hypot(*beta)), float(stats.f.sf(F, 2, G - 1))


def run_rep(persons, k, n_people, n_trials, schedule, gen, b, level, rng):
    """One simulated study. Returns results per method."""
    idx = rng.choice(len(persons), n_people, replace=False)
    defs = ["bin_D1", "bin_D2", "bin_D3", "bin_D4", "bin_D5", "bin_D1e", "bin_D2e"]
    endeq = {"bin_D1e", "bin_D2e"}
    d = {m: [] for m in defs}
    t_lab = {m: [] for m in defs}
    t_ref, betas, betas_true, ys, phis = [], [], [], [], []

    for i in idx:
        p = persons[i]
        ci, lat = place_stimuli(p, n_trials, schedule, rng)
        if len(ci) < 20:
            continue
        eff = true_effect(gen, b, lat, p["rr"][ci], p["rt"][ci])
        if level == 2 and b > 0:
            eff = eff * (1 + rng.normal(0, SD_EFFECT_VAR))
        y = rng.normal(0, SD_PERSON) + eff + trial_noise(len(ci), level, rng)

        lat_a, rr_a, rt_a, offset = analysis_view(p, ci, lat, level, rng)
        n = len(ci)
        kk = p.get("k", k)   # D3: the person's leave-one-out k if set, else the shared k
        s = {"bin_D1": np.minimum(FIXED_MS, rr_a), "bin_D2": rt_a, "bin_D3": kk * rr_a,
             "bin_D4": np.full(n, D4_FRACTION * p["rr_mean"]),
             "bin_D5": np.full(n, p["rt_med"] + offset)}
        s["bin_D1e"], s["bin_D2e"] = s["bin_D1"], s["bin_D2"]
        for m in defs:
            if m in endeq:
                d[m].append(two_bin_endeq(y, lat_a, s[m], rr_a))
                t_lab[m].append(two_bin_endeq(eff, lat_a, s[m], rr_a))
            else:
                d[m].append(two_bin(y, lat_a, s[m]))
                t_lab[m].append(two_bin(eff, lat_a, s[m]))
        t_ref.append(two_bin(eff, lat, p["rt"][ci]))   # true electrical-systole contrast

        phi = 2 * np.pi * lat_a / rr_a
        betas.append(harmonic_betas(y, phi))
        betas_true.append(harmonic_betas(eff, phi))
        ys.append(y)
        phis.append(phi)

    res = {}
    truth_ref = np.nanmean(t_ref) if t_ref else np.nan
    for m in defs:
        est, pv, lo, hi = ttest_group(np.array(d[m]))
        tl = np.nanmean(t_lab[m]) if t_lab[m] else np.nan
        res[m] = {"est": est, "p": pv, "truth_label": tl, "truth_ref": truth_ref,
                  "cover_label": (lo <= tl <= hi) if not np.isnan(lo) else np.nan,
                  "cover_ref": (lo <= truth_ref <= hi) if not np.isnan(lo) else np.nan}
    amp_true = float(np.hypot(*np.mean(betas_true, axis=0))) if betas_true else np.nan
    amp, pv = hotelling(np.array(betas)) if betas else (np.nan, np.nan)
    res["harm_2stage"] = {"est": amp, "p": pv, "truth_label": amp_true, "truth_ref": np.nan,
                          "cover_label": np.nan, "cover_ref": np.nan}
    amp, pv = pooled_fe(ys, phis) if len(ys) >= 3 else (np.nan, np.nan)
    res["harm_pooled"] = {"est": amp, "p": pv, "truth_label": amp_true, "truth_ref": np.nan,
                          "cover_label": np.nan, "cover_ref": np.nan}
    return res