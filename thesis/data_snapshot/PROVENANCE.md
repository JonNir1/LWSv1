# Data snapshot provenance

Built 2026-08-14 from LWSv1 commit `52a1f4a1c940cc6af1c70897c12558b561f7bc18`, by `thesis/scripts/build_snapshot.py`.

This is a one-time frozen snapshot, not a live view of the pipeline - see the "Existing Data" section of
`thesis/research_questions_and_analysis_plan.md` for why, and what that means if the pipeline changes later.

## Pinned parameters

| parameter                             | value                |
|---------------------------------------|----------------------|
| `on_target_threshold_dva`             | 1.75                 |
| `visit_merging_time_threshold`        | 100.0                |
| `identification_actions`              | ['MARK_AND_CONFIRM'] |
| `min_gaze_coverage`                   | 80                   |
| `min_fixation_rate`                   | 2                    |
| `min_ms_before_trial_end` (LWS only)  | 1000                 |
| `min_fixations_from_strip` (LWS only) | 3                    |
| `drop_bad_eye`                        | True                 |
| `drop_outliers`                       | False                |

`is_lws`/`is_target_return`/`is_identification` are computed independent of trial validity (see CODE_REVIEW.md L8) -
they include visits from invalid trials. Use `metadata.is_valid_trial` yourself if you want to exclude those.

## Row counts

| table           | rows   |
|-----------------|--------|
| icons           | 291420 |
| eye_movements   | 285286 |
| identifications | 3674   |
| visits          | 6964   |
| metadata        | 1619   |

`is_lws`: 1982 visits. `is_target_return`: 1763 visits.
`is_identification`: 2683 visits.
`is_valid_trial`: 1316/1619 trials.

To regenerate: re-run `python thesis/scripts/build_snapshot.py` from the repo root, in the main checkout's venv.
