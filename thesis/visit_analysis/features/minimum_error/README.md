# Minimum fixation error

Minimum error is the smallest distance from any member fixation of a visit to the center of the assigned object, in degrees of visual angle (DVA). The main script generates the main and DIS-overlap sensitivity figures. The distributions script uses the main statistics and subject medians to draw percentage bars and a smoothed density. All four figures go under `graphs/`.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. The shared builder reads `visits.pkl`, `eye_movements.pkl` and `icons.pkl` from the frozen snapshot. Put the two main sample CSVs in one input directory and pass the path to the DIS membership CSV separately.

| Input | Topic branch |
| --- | --- |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build-main-sample` |
| `dis_visit_sample_main_filtered.csv`, `dis_visit_fixations.csv` | `build-dis-sample` |

```powershell
$visit = "thesis/visit_analysis"
$feature = "$visit/features/minimum_error"
python "$visit/helper_tables/build_visit_object_distance_features.py" --input-dir "PATH_TO_VISIT_TABLES" --snapshot-dir "thesis/data_snapshot" --dis-members-path "PATH_TO_DIS_VISIT_FIXATIONS_CSV" --output "distance-input/results/visit_object_distance_features.csv"
python "$feature/plot_minimum_error.py" --input-dir "distance-input" --output-dir "minimum-error-run"
python "$feature/plot_minimum_error_distributions.py" --input-dir "distance-input" --output-dir "minimum-error-run"
```

Use fresh output directories. The analysis saves subject medians under `results/` and a statistical summary in `results_summary.csv`. The distributions script uses those outputs without modifying them.

Verification used the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
