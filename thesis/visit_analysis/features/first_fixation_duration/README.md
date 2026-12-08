# First fixation duration

The analysis compares the duration of the first fixation in each visit. The main script creates both the main figure and a sensitivity figure excluding DIS visits that overlap target visits. The other two scripts add identification visits, with and without visits whose first fixation overlaps the identification response. All four figures go under `graphs/`.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. The input directory should contain the following generated tables at the listed paths.

| Input | Builder |
| --- | --- |
| `results/visit_time_features.csv` | Shared builder documented in the [fixation count README](https://github.com/naamafurst/LWSv1/tree/plot-fixation-count/thesis/visit_analysis/features/fixation_count) |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build_main_visit_sample.py` on `build-main-sample` |
| `identification_visits_main.csv` | `build_identification_visits.py` on `build-id-sample` |
| `identification_visits_main_no_first_fixation_response.csv` | `build_identification_no_first_fixation_response.py` on `build-id-sample` |

The snapshot directory supplies `eye_movements.pkl`. Use a fresh output directory. The scripts save subject medians under `results/` and statistical results to a feature-local `results_summary.csv`.

```powershell
$feature = "thesis/visit_analysis/features/first_fixation_duration"
python "$feature/plot_first_fixation_duration.py" --input-dir "PATH_TO_VISIT_TABLES" --snapshot-dir "thesis/data_snapshot" --output-dir "first-fixation-duration-run"
python "$feature/plot_first_fixation_duration_with_identification.py" --input-dir "PATH_TO_VISIT_TABLES" --snapshot-dir "thesis/data_snapshot" --output-dir "first-fixation-duration-run"
python "$feature/plot_first_fixation_duration_identification_no_first_fixation_response.py" --input-dir "PATH_TO_VISIT_TABLES" --snapshot-dir "thesis/data_snapshot" --output-dir "first-fixation-duration-run"
```

Verification used the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
