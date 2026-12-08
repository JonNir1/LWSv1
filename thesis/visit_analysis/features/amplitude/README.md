# Incoming saccade amplitude

The three scripts generate the main comparison, the comparison with identification visits, and the sensitivity analysis excluding DIS visits that overlap target visits. All three figures are saved under `graphs/`.

Run from the repository root with Python and NumPy, pandas, SciPy, statsmodels and Matplotlib installed. Give `--input-dir` a directory containing these locally generated tables together.

| Required CSV | Builder | Topic branch |
| --- | --- | --- |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build_main_visit_sample.py` | `build-main-sample` |
| `dis_visit_sample_main_filtered.csv` and `dis_visit_sample_sensitivity_no_target_overlap.csv` | `filter_dis_visits.py` | `build-dis-sample` |
| `identification_visits_main.csv` | `build_identification_visits.py` | `build-id-sample` |

```powershell
$feature = "thesis/visit_analysis/features/amplitude"
python "$feature/plot_amplitude.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "amplitude-run"
python "$feature/plot_amplitude_with_identification.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "amplitude-run"
python "$feature/plot_amplitude_sensitivity.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "amplitude-run"
```

Use a fresh output directory for each run. By default the scripts read from `thesis/visit_analysis/` and write to the feature folder. They save the generated subject tables under `results/` and update a feature-local `results_summary.csv`.

The figures were reproduced from the existing Codex LWS visit tables derived from the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
