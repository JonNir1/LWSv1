# Incoming saccade duration

`plot_duration.py` generates the main comparison and the sensitivity analysis excluding DIS visits that overlap target visits. `plot_duration_with_identification.py` generates the comparison with identification visits. The three figures share the `graphs/` directory.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. Put the four generated input CSVs in a single directory.

| Input | Topic branch and builder |
| --- | --- |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build-main-sample`, `build_main_visit_sample.py` |
| `dis_visit_sample_main_filtered.csv`, `dis_visit_sample_sensitivity_no_target_overlap.csv` | `build-dis-sample`, `filter_dis_visits.py` |
| `identification_visits_main.csv` | `build-id-sample`, `build_identification_visits.py` |

```powershell
$feature = "thesis/visit_analysis/features/incoming_saccade_duration"
python "$feature/plot_duration.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "duration-run"
python "$feature/plot_duration_with_identification.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "duration-run"
```

Use a fresh output directory for each run. The input directory defaults to `thesis/visit_analysis/`. The output directory defaults to this feature folder. The scripts save subject tables under `results/` and update a feature-local `results_summary.csv`.

Verification used the existing Codex LWS visit tables derived from the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
