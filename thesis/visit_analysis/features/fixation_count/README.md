# Fixation count per visit

`plot_fixation_count.py` generates the main and sensitivity figures. The sensitivity analysis excludes DIS visits that overlap target visits. Both figures are saved under `graphs/`.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. The shared `helper_tables/build_visit_time_features.py` script creates the local input table from the frozen `visits.pkl` and `eye_movements.pkl` snapshot and these generated visit tables:

| Input | Topic branch |
| --- | --- |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build-main-sample` |
| `dis_visit_sample_main_filtered.csv` and `dis_visit_fixations.csv` | `build-dis-sample` |

Put the two main sample tables together in `PATH_TO_VISIT_TABLES` and pass the DIS membership CSV path separately.

```powershell
$visit = "thesis/visit_analysis"
python "$visit/helper_tables/build_visit_time_features.py" --input-dir "PATH_TO_VISIT_TABLES" --snapshot-dir "thesis/data_snapshot" --dis-members-path "PATH_TO_DIS_VISIT_FIXATIONS_CSV" --output "fixation-input/results/visit_time_features.csv"
python "$visit/features/fixation_count/plot_fixation_count.py" --input-dir "fixation-input" --output-dir "fixation-run"
```

Use a fresh output directory when reproducing the figures. Subject-mean tables are saved under `results/`, and the statistical summary is saved to `results_summary.csv`.

Verification rebuilt the source table using the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
