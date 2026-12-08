# Fixation spread

Fixation spread is the root mean square (RMS) of the distances from the member fixations in a visit to the center of the assigned object, in degrees of visual angle (DVA). In a single-fixation visit it equals that fixation's distance to the object center.

The main script generates the main and DIS-overlap sensitivity figures. The distributions script uses the main statistics and subject medians to draw percentage bars and a smoothed density. All four figures go under `graphs/`.

Run from the repository root with Python, NumPy, pandas, SciPy, statsmodels and Matplotlib. The input directory should contain `results/visit_object_distance_features.csv`. See the [minimum error README](https://github.com/naamafurst/LWSv1/tree/plot-minimum-error/thesis/visit_analysis/features/minimum_error) for the shared builder and its inputs. The builder is in `thesis/visit_analysis/helper_tables/build_visit_object_distance_features.py` on `plot-minimum-error`.

```powershell
$feature = "thesis/visit_analysis/features/fixation_spread"
python "$feature/plot_fixation_spread.py" --input-dir "PATH_TO_DISTANCE_INPUT" --output-dir "fixation-spread-run"
python "$feature/plot_fixation_spread_distributions.py" --input-dir "PATH_TO_DISTANCE_INPUT" --output-dir "fixation-spread-run"
```

Use fresh output directories. The main script saves subject medians under `results/` and a statistical summary in `results_summary.csv`. The distributions script uses those outputs without modifying them.

Verification used the distance table rebuilt from the frozen snapshot dated 2026-08-30, LWSv1 commit `22f0000d0b5f1f497c5056f93d9a58949fa55c20`.
