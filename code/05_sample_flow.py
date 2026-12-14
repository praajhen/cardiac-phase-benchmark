"""Sample flow: why usable Autonomic Aging participants are missing from the analysis."""
import numpy as np
import pandas as pd
import crm_io as io

DS = "autonomic-aging"
ECG_CHANNELS = ["ECG1", "ECG2", "ECG"]

info = pd.read_csv(io.RAW / DS / "subject-info.csv")
idc = io.find_col(info, io.ID_COLS, "participant id")
agec = io.find_col(info, ["Age_group", "age_group", "agegroup"], "age group")
info["id"] = info[idc].map(lambda x: io.norm_id(x, DS))
print(f"subject-info: {len(info)} rows; with age group: {info[agec].notna().sum()}")
usable = info[info[agec].notna()].copy()

per = pd.read_csv(io.RESULTS / f"aim1_person_{DS}.csv")
pid = io.find_col(per, io.ID_COLS, "person id")
in_aim1 = set(per[pid].map(lambda x: io.norm_id(x, DS)))
print(f"Aim 1 person table: {len(in_aim1)} people")

rows = []
for rid in usable.id:
    r = dict(id=rid, raw=False, channels="", duration_min=np.nan, beats_file=False,
             n_beats=np.nan, n_valid=np.nan, pct_valid=np.nan, in_aim1=rid in in_aim1, reason="")
    hea = io.RAW / DS / f"{rid}.hea"
    if hea.exists():
        r["raw"] = True
        try:
            fs, dur, names = io.record_info(DS, rid)
            r["channels"] = ",".join(names)
            r["duration_min"] = dur / 60
            if not any(c in names for c in ECG_CHANNELS):
                r["reason"] = "no ECG channel"
        except Exception as e:
            r["reason"] = f"header error: {e}"
    else:
        r["reason"] = "raw record not found"
    bf = io.DERIVED / DS / f"{rid}_beats.csv"
    if bf.exists():
        r["beats_file"] = True
        try:
            beats, _, _ = io.load_beats(DS, rid)
            r["n_beats"] = len(beats)
            r["n_valid"] = int(beats.ok.sum())
            r["pct_valid"] = 100 * beats.ok.mean() if len(beats) else 0
        except Exception as e:
            r["reason"] = r["reason"] or f"beats file unreadable: {e}"
    elif not r["reason"]:
        r["reason"] = "no beats file (delineation failed or skipped)"
    if r["beats_file"] and not r["in_aim1"] and not r["reason"]:
        r["reason"] = "beats file exists but dropped in 03_phase_agreement.py (check minimum valid beats or quality rule)"
    rows.append(r)

tab = pd.DataFrame(rows)
miss = tab[~tab.in_aim1]
miss.to_csv(io.RESULTS / f"aim1_missing_{DS}.csv", index=False)
print(f"\nMissing from Aim 1: {len(miss)}")
print(miss.round(2).to_string(index=False) if len(miss) else "  none")

extra = in_aim1 - set(usable.id)
if extra:
    print(f"\nIn Aim 1 but without an age group in subject-info: {len(extra)}")