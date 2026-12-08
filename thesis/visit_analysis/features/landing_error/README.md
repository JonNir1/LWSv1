# Landing error

Landing error is the distance from the first fixation of a visit to the center of its assigned object, in degrees of visual angle (DVA).

| Script | Figures |
| --- | --- |
| `plot_landing_error.py` | Main analysis and sensitivity excluding DIS visits that overlap target visits |
| `plot_landing_error_with_identification.py` | Four-group comparison including identification visits |
| `plot_landing_error_identification_no_first_fixation_response.py` | Four-group sensitivity excluding ID visits whose first fixation overlaps the response |
| `plot_landing_error_distributions.py` | Percentage bars and reflected kernel density for the main sample, using the existing main-analysis statistics and subject medians |

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. Place the following generated inputs together in the input directory.

| Input CSV | Builder |
| --- | --- |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build_main_visit_sample.py` on `build-main-sample` |
| `dis_visit_sample_main_filtered.csv`, `dis_visit_sample_sensitivity_no_target_overlap.csv` | `filter_dis_visits.py` on `build-dis-sample` |
| `identification_visits_main.csv`, `identification_visits_main_no_first_fixation_response.csv` | `build_identification_visits.py` and `build_identification_no_first_fixation_response.py` on `build-id-sample` |

The snapshot directory supplies `icons.pkl`. Use a fresh output directory. Run the main script before the distribution script in the same output directory.

```powershell
$feature = "thesis/visit_analysis/features/landing_error"
$paths = @("--input-dir", "PATH_TO_VISIT_TABLES", "--snapshot-dir", "thesis/data_snapshot", "--output-dir", "landing-error-run")
python "$feature/plot_landing_error.py" @paths
python "$feature/plot_landing_error_with_identification.py" @paths
python "$feature/plot_landing_error_identification_no_first_fixation_response.py" @paths
python "$feature/plot_landing_error_distributions.py" @paths
```

All figures go under `graphs/`. The analysis scripts save subject medians under `results/` and statistical summaries in `results_summary.csv`. Verification used the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
