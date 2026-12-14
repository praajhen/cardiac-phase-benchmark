"""ECG helpers: quality, R-peak and T-wave end detection (NeuroKit2), beat table."""
import numpy as np
import pandas as pd
import neurokit2 as nk


def fill_nans(x):
    """Interpolate missing samples so the filters don't break."""
    s = pd.Series(x)
    if s.isna().any():
        s = s.interpolate().bfill().ffill()
    return s.to_numpy()


def ecg_quality(ecg, fs, minutes=5):
    """Mean NeuroKit2 quality (0-1) over the first few minutes."""
    seg = fill_nans(ecg[: int(minutes * 60 * fs)])
    clean = nk.ecg_clean(seg, sampling_rate=fs)
    _, info = nk.ecg_peaks(clean, sampling_rate=fs)
    q = nk.ecg_quality(clean, rpeaks=info["ECG_R_Peaks"], sampling_rate=fs)
    return float(np.nanmean(q))


def delineate_ecg(ecg, fs, chunk_min=5):
    """R-peaks and T-wave ends, processed in chunks.

    Returns R-peak samples, T-end samples (NaN if not found) and the
    chunk number of each beat. The first and last beat of every chunk
    are dropped to avoid edge effects.
    """
    ecg = fill_nans(ecg)
    step = int(chunk_min * 60 * fs)
    r_all, t_all, c_all = [], [], []
    for k, start in enumerate(range(0, len(ecg), step)):
        seg = ecg[start:start + step]
        if len(seg) < 10 * fs:
            continue
        clean = nk.ecg_clean(seg, sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs)
              
        r = np.asarray(info["ECG_R_Peaks"], dtype=int)
        # drop false detections: peaks much smaller than the typical R-peak
        amp = clean[r]
        r = r[amp > 0.5 * np.median(amp)]
        if len(r) < 4:
            continue
        try:
            _, waves = nk.ecg_delineate(clean, r, sampling_rate=fs, method="dwt")
            toff = np.asarray(waves["ECG_T_Offsets"], dtype=float)
        except Exception:
            toff = np.full(len(r), np.nan)
        m = min(len(r), len(toff))
        r, toff = r[1:m - 1], toff[1:m - 1]
        r_all.append(r + start)
        t_all.append(toff + start)
        c_all.append(np.full(len(r), k))
    if not r_all:
        return np.array([], int), np.array([]), np.array([], int)
    return np.concatenate(r_all), np.concatenate(t_all), np.concatenate(c_all)


def beat_table(r, toff, chunk, fs):
    """One row per beat with RR, R-to-T-end and validity flags."""
    rr = np.full(len(r), np.nan)
    rr[:-1] = np.diff(r) / fs * 1000
    same_chunk = np.zeros(len(r), bool)
    same_chunk[:-1] = chunk[1:] == chunk[:-1]
    rr[~same_chunk] = np.nan  # no RR across chunk boundaries

    rt = (toff - r) / fs * 1000
    prev_rr = np.roll(rr, 1)
    prev_rr[0] = np.nan

    with np.errstate(invalid="ignore"):
        ok_rr = (rr >= 300) & (rr <= 2000)
        jump = np.abs(rr - prev_rr) / prev_rr > 0.20
        jump = np.where(np.isnan(jump), False, jump)
        ok_rt = (rt >= 150) & (rt <= 600) & (rt < rr)
        # drop T-end outliers relative to the person's running median
        rt_med = pd.Series(np.where(ok_rt, rt, np.nan)).rolling(61, center=True, min_periods=10).median().to_numpy()
        ok_rt = ok_rt & (np.abs(rt - rt_med) <= 50)

    return pd.DataFrame({
        "r_sample": r,
        "r_time_s": r / fs,
        "rr_ms": rr,
        "t_end_sample": toff,
        "rt_ms": rt,
        "valid_rr": ok_rr & ~jump,
        "valid_t": ok_rt,
        "valid": ok_rr & ~jump & ok_rt,
    })


def summarise(beats, fs, duration_min):
    """Person-level quality summary from a beat table."""
    v = beats[beats["valid"]]
    return {
        "fs": fs,
        "duration_min": round(duration_min, 1),
        "n_beats": len(beats),
        "pct_valid": round(100 * beats["valid"].mean(), 1) if len(beats) else 0,
        "pct_t_found": round(100 * beats["t_end_sample"].notna().mean(), 1) if len(beats) else 0,
        "mean_hr_bpm": round(60000 / v["rr_ms"].mean(), 1) if len(v) else np.nan,
        "median_rr_ms": round(v["rr_ms"].median(), 1) if len(v) else np.nan,
        "median_rt_ms": round(v["rt_ms"].median(), 1) if len(v) else np.nan,
        "iqr_rt_ms": round(v["rt_ms"].quantile(0.75) - v["rt_ms"].quantile(0.25), 1) if len(v) else np.nan,
    }