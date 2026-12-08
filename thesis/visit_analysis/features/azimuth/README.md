# Incoming saccade azimuth

The selected analysis creates a four-group A/B figure with pooled polar histograms and participant means of cosine and sine. It runs separate Friedman tests with Holm correction across the two components. A component that passes the omnibus threshold gets two-sided paired Wilcoxon tests for LWS–TR, LWS–DIS and LWS–ID. Holm correction uses the six planned comparisons, assigning p = 1 to untested comparisons for the correction only.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. Put the following generated inputs in one directory.

| Input CSV | Builder |
| --- | --- |
| `visit_sample_main_duration_count_amplitude_filtered.csv` | `build_main_visit_sample.py` on `build-main-sample` |
| `dis_visit_sample_main_filtered.csv` | `filter_dis_visits.py` on `build-dis-sample` |
| `identification_visits_main.csv` | `build_identification_visits.py` on `build-id-sample` |

```powershell
$feature = "thesis/visit_analysis/features/azimuth"
$paths = @("--input-dir", "PATH_TO_VISIT_TABLES", "--output-dir", "azimuth-run")
python "$feature/analyze_azimuth_components.py" @paths
python "$feature/plot_azimuth_components.py" @paths
```

Use a fresh output directory. The analysis creates the subject means and the five selected statistical rows in `results/azimuth_components_subject_means.csv` and `results/azimuth_components_statistics.csv`. The second command renders `graphs/azimuth_components_A_B.png`.

The permutation and MANOVA implementations are retained in [archived_statistical_tests](archived_statistical_tests/README.md). Verification used the existing visit tables derived from the frozen snapshot dated 2026-08-30 (LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`).
