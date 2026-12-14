"""R-peaks and T-wave ends for every Autonomic Aging record (NeuroKit2), saved as beat tables."""
import time
import warnings
import pandas as pd
import wfdb
import crm_ecg
import crm_io as io

warnings.filterwarnings("ignore")

DS = "autonomic-aging"
CANDIDATES = ["ECG1", "ECG2", "ECG"]
TEST_N = None          # a number runs only the first N records, None runs everyone

raw_dir = io.RAW / DS
out_dir = io.DERIVED / DS
out_dir.mkdir(parents=True, exist_ok=True)

info = pd.read_csv(raw_dir / "subject-info.csv")
usable = info[info["Age_group"].notna() & info["Sex"].notna()]
ids = [f"{int(x):04d}" for x in usable["ID"]]
if TEST_N:
    ids = ids[:TEST_N]

rows = []
t0 = time.time()
for i, rid in enumerate(ids, 1):
    beat_file = out_dir / f"{rid}_beats.csv"
    row = {"id": rid}
    try:
        rec = wfdb.rdrecord(str(raw_dir / rid))
        fs = rec.fs
        duration = rec.sig_len / fs / 60
        chans = [c for c in CANDIDATES if c in rec.sig_name]

        # use the first lead unless its quality is low, then the cleanest one
        qual = {c: crm_ecg.ecg_quality(rec.p_signal[:, rec.sig_name.index(c)], fs) for c in chans}
        preferred = chans[0]
        best = preferred if (qual[preferred] >= 0.5 or len(chans) == 1) else max(qual, key=qual.get)
        row.update({"channel": best, "quality": round(qual[best], 3)})

        if beat_file.exists():   # resume: reuse saved beats
            beats = pd.read_csv(beat_file)
        else:
            ecg = rec.p_signal[:, rec.sig_name.index(best)]
            r, toff, chunk = crm_ecg.delineate_ecg(ecg, fs)
            beats = crm_ecg.beat_table(r, toff, chunk, fs)
            beats.to_csv(beat_file, index=False)

        row.update(crm_ecg.summarise(beats, fs, duration))
        row["error"] = ""
    except Exception as e:
        row["error"] = str(e)[:200]
    rows.append(row)
    print(f"{i}/{len(ids)}: {row.get('pct_valid', '-')}% valid, "
          f"RT {row.get('median_rt_ms', '-')} ms, {(time.time() - t0) / 60:.1f} min")

summary = pd.DataFrame(rows)
summary.to_csv(out_dir / f"summary_{DS}.csv", index=False)
print(f"\nSaved summary: {len(summary)} people, {(summary['error'] != '').sum()} errors")
