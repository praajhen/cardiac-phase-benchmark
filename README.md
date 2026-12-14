# Benchmarking cardiac phase definitions

Code for "Benchmarking cardiac phase definitions in psychophysiology: Recommendations across age, sex and heart-rate variation".

## Data

Download the Autonomic Aging database (Schumann & Bär, 2022) from PhysioNet into `data/raw/autonomic-aging/`:

```
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw/autonomic-aging https://physionet.org/files/autonomic-aging-cardiovascular/1.0.0/
```

Results and figures are written to `results/` and `figures/`.

## Run order

Run the scripts in `code/` in this order:

| Script | What it does |
|---|---|
| 01_metadata_summary.py | Sample description |
| 02_delineate_ecg.py | R-peaks and T-wave ends (NeuroKit2) |
| 03_phase_agreement.py | D1 vs T-wave end per person |
| 04_exclusions.py | Exclusion rule |
| 05_sample_flow.py | Sample flow |
| 06_clean_summary.py | Table 2 |
| 07_definitions.py | D1 to D5, diastole windows, Table 3, Table S1 |
| 08_d5_split_half.py | D5 split-half check |
| 09_lead_comparison.py | ECG1 vs ECG2 |
| 10_tend_methods.py | Wavelet vs trapezium T-wave end |
| 11_bp_timing.py | Finger blood pressure timing |
| 12_simulate.py | Simulations |
| 13_phase_coverage.py | Figure S2 |
| 14_figures.py | Figures 1 to 3, S1 and S3 |

`12_simulate.py` takes several hours; set `QUICK = True` for a short test run.

## License

MIT
