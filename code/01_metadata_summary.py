"""Sample description from the Autonomic Aging metadata (subject-info.csv)."""
import os
import pandas as pd
import crm_io as io

aging_dir = io.RAW / "autonomic-aging"
info = pd.read_csv(aging_dir / "subject-info.csv")

hea_ids = {int(f[:4]) for f in os.listdir(aging_dir) if f.endswith(".hea")}
info["has_record"] = info["ID"].isin(hea_ids)

print("Rows in metadata:", len(info))
print("Recordings found:", len(hea_ids))
print("Rows with a recording:", info["has_record"].sum())
print("\nMissing values per column:")
print(info.isna().sum())

usable = info[info["has_record"] & info["Age_group"].notna() & info["Sex"].notna()].copy()
print("\nUsable participants (recording + age + sex):", len(usable))
print("\nCount by age group and sex:")
print(pd.crosstab(usable["Age_group"], usable["Sex"], margins=True))
print("\nCount by device:")
print(usable["Device"].value_counts())
print("\nRecording length (min):")
print(usable["Length"].describe())

usable["Age_cat"] = pd.cut(usable["Age_group"], bins=[0, 3, 8, 15],
                           labels=["Young 18-29", "Middle 30-54", "Older 55-92"])
print(pd.crosstab(usable["Age_cat"], usable["Device"], margins=True))
