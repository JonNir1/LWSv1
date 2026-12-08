# Mean fixation duration per visit

Mean fixation duration is total fixation time divided by fixation count within a visit. The script generates the main comparison and a sensitivity comparison excluding DIS visits that overlap target visits. Both figures go under `graphs/`.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. The script reads `results/visit_time_features.csv` relative to the input directory. See the [fixation count README](https://github.com/naamafurst/LWSv1/tree/plot-fixation-count/thesis/visit_analysis/features/fixation_count) for the shared table builder and its inputs. The builder is in `thesis/visit_analysis/helper_tables/build_visit_time_features.py` on `plot-fixation-count`.

```powershell
python "thesis/visit_analysis/features/mean_fixation_duration/plot_mean_fixation_duration.py" --input-dir "PATH_TO_VISIT_TABLES" --output-dir "mean-fixation-duration-run"
```

Use a fresh output directory. The input defaults to `thesis/visit_analysis/` and the output defaults to this feature folder. The script writes subject medians under `results/` and the statistical summary to `results_summary.csv`.

Verification used the rebuilt visit table from the frozen snapshot built on 2026-08-30 from LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
