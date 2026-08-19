# Data snapshot provenance

Built 2026-08-19 from LWSv1 commit `e4ffce795199987676b8190c8b001dd1d48bd75e`, by `thesis/scripts/build_snapshot.py`.

This is a one-time frozen snapshot, not a live view of the pipeline - see the "Existing Data" section of
`thesis/research_questions_and_analysis_plan.md` for why, and what that means if the pipeline changes later.

## Pinned parameters

| parameter | value |
| --- | --- |
| `on_target_threshold_dva` | 1.75 |
| `visit_merging_time_threshold` | 100.0 |
| `identification_actions` | ['MARK_AND_CONFIRM'] |
| `min_gaze_coverage` | 80 |
| `min_fixation_rate` | 2 |
| `min_ms_before_trial_end` (LWS only, live from pipeline.config, not pinned) | 1000 |
| `min_fixations_from_strip` (LWS only, live from pipeline.config, not pinned) | 3 |
| `drop_bad_eye` | True |
| `drop_outliers` | False (outlier-flagged events are kept in; filter via `is_outlier`/`outlier_reasons` yourself) |

`is_lws`/`is_target_return`/`is_identification` do not depend on trial validity (event-level and trial-level
criteria are decoupled, CODE_REVIEW.md L8) - they include visits from invalid trials. Use `metadata.is_valid_trial`
yourself if you want to exclude those.

## Row counts

| table | rows |
| --- | --- |
| icons | 291420 |
| eye_movements | 285286 |
| identifications | 3674 |
| visits | 6964 |
| metadata | 1619 |

`is_lws`: 1982 visits. `is_target_return`: 1763 visits.
`is_identification`: 2683 visits.
`is_valid_trial`: 1316/1619 trials.

To regenerate: re-run `python thesis/scripts/build_snapshot.py` from the repo root, in the main checkout's venv.
