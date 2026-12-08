# Incoming saccade directionness

Directionness is the angle in degrees between the previous and incoming saccades. `plot_directionness.py` generates the main comparison and the sensitivity analysis excluding DIS visits that overlap target visits. `plot_directionness_with_identification.py` generates the four-group comparison with identification visits. All three figures share the `graphs/` directory.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. Organize the generated inputs under a single input directory using these relative paths.

| Input | Builder and topic branch |
| --- | --- |
| `directionness_visit_sample.csv` | `build_directionness_sample.py` on `build-directionness-sample` |
| `identification_visits_main.csv`, `identification_visits_main_directionness.csv`, `helper_tables/identification_directionness_eligibility.csv` | `build_identification_visits.py` on `build-id-sample` |

```powershell
$feature = "thesis/visit_analysis/features/directionness"
python "$feature/plot_directionness.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "directionness-run"
python "$feature/plot_directionness_with_identification.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "directionness-run"
```

Use a fresh output directory for each run. The scripts default to reading from `thesis/visit_analysis/` and writing to this feature folder. Subject tables are saved under `results/` and the summary is saved to a feature-local `results_summary.csv`.

Verification used the existing Codex LWS visit tables derived from the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
