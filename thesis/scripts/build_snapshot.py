"""
One-time script that builds the frozen data snapshot handed to the BSc thesis student.

Run from the repo root, in the main checkout's venv:
    python thesis/scripts/build_snapshot.py

Produces five pickles plus a PROVENANCE.md under thesis/data_snapshot/ (gitignored - the pickles are not
committed, only this script is). Thresholds below are pinned as literals rather than imported live from
pipeline.config, so a future change to the lab's defaults cannot silently change her numbers. Re-run by hand
whenever the underlying pipeline output changes in a way that should propagate to her (see CODE_REVIEW.md for
what's currently open), and hand her the refreshed thesis/data_snapshot/ folder.

Does not persist anything back into the lab's own pipeline output (cnfg.OUTPUT_PATH) - this only reads from
there and writes into thesis/data_snapshot/.
"""
import os
import subprocess
from datetime import date

import config as cnfg
import pipeline.config as pcfg
from analysis.helpers.read_data import load_data
from data_models.LWSEnums import SubjectActionCategoryEnum
from pipeline.stage3_classify.event_classification import (
    is_on_target,
    is_before_identification,
    is_after_identification,
    identification_time_lookup,
)

# Pinned thresholds - literal values, matching pipeline/config.py's defaults at the time this was written.
# Do not replace with `import pipeline.config as pcfg; pcfg.ON_TARGET_THRESHOLD_DVA` etc: the whole point is that
# this snapshot's numbers don't move if the lab's defaults do.
#
# The LWS-visit thresholds (time-to-trial-end, fixations-from-strip) are NOT pinnable the same way:
# build_event_classification_funnel reads pcfg.DEFAULT_MIN_MS_BEFORE_TRIAL_END/DEFAULT_MIN_FIXATIONS_FROM_STRIP
# live internally and has no override parameter for them. `pcfg` is imported below only to report the values
# actually used in PROVENANCE.md, not to pin them - if the lab changes those two defaults, this snapshot's
# is_lws counts will move on the next regeneration even though everything else here stays pinned.
ON_TARGET_THRESHOLD_DVA = 1.75
VISIT_MERGING_TIME_THRESHOLD = 100.0
IDENTIFICATION_ACTIONS = [SubjectActionCategoryEnum.MARK_AND_CONFIRM]
MIN_GAZE_COVERAGE = 80
MIN_FIXATION_RATE = 2

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "..", "data_snapshot")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_SCRIPT_DIR, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def build() -> None:
    data = load_data(
        cnfg.OUTPUT_PATH,
        drop_bad_eye=True,
        drop_outliers=False,  # keep outlier-flagged events in; she filters via `is_outlier`/`outlier_reasons` herself
        on_target_threshold_dva=ON_TARGET_THRESHOLD_DVA,
        visit_merging_time_threshold=VISIT_MERGING_TIME_THRESHOLD,
        identification_actions=IDENTIFICATION_ACTIONS,
        min_gaze_coverage=MIN_GAZE_COVERAGE,
        min_fixation_rate=MIN_FIXATION_RATE,
    )

    # visits + is_lws / is_target_return / is_identification
    #
    # is_lws/is_target_return come straight from the stage-3 event funnels. They used to silently also require
    # is_valid_trial (CODE_REVIEW.md L8), which this script worked around by calling
    # check_lws_criteria/check_target_return_criteria directly instead of reading event_funnels - that workaround
    # is gone now that L8 is fixed upstream (event funnels contain only event-level criteria; see
    # pipeline/stage3_classify/build_funnels.py). is_identification has no funnel equivalent at all (the funnel
    # code only distinguishes before/after identification, not "during"), so it's derived directly from the same
    # predicates the funnels use internally.
    visits = data.visits.copy()
    ident_time = identification_time_lookup(data.identifications)
    on_target = is_on_target(visits, ON_TARGET_THRESHOLD_DVA, event_type="visit")
    before = is_before_identification(visits, ident_time)
    after = is_after_identification(visits, ident_time)
    visits["is_lws"] = data.event_funnels["lws_visit"]["is_lws"].to_numpy()
    visits["is_target_return"] = data.event_funnels["target_return_visit"]["is_target_return"].to_numpy()
    visits["is_identification"] = (on_target & ~before & ~after).to_numpy()

    # sanity check: is_lws implies before; is_target_return == on_target & after exactly; and
    # {before, is_identification, after} partition the on-target visits. Cheap guard so a broken build fails
    # loudly rather than silently.
    assert (~visits["is_lws"] | before).all(), "is_lws must imply before_identification"
    assert (visits["is_target_return"] == (on_target & after)).all(), \
        "is_target_return must equal on_target & after_identification exactly"
    partition_count = before.astype(int) + visits["is_identification"].astype(int) + after.astype(int)
    assert (partition_count[on_target] == 1).all(), \
        "before/is_identification/after must partition the on-target visits"

    # metadata + is_valid_trial (bottom-line only, not the intermediate criteria)
    metadata = data.metadata.merge(
        data.trial_funnel[["subject", "trial", "is_valid_trial"]],
        on=["subject", "trial"],
        how="left",
    )
    assert metadata["is_valid_trial"].notna().all(), "every trial in metadata must get a validity verdict"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data.icons.to_pickle(os.path.join(OUTPUT_DIR, "icons.pkl"))
    data.eye_movements.to_pickle(os.path.join(OUTPUT_DIR, "eye_movements.pkl"))
    data.identifications.to_pickle(os.path.join(OUTPUT_DIR, "identifications.pkl"))
    visits.to_pickle(os.path.join(OUTPUT_DIR, "visits.pkl"))
    metadata.to_pickle(os.path.join(OUTPUT_DIR, "metadata.pkl"))

    provenance = f"""# Data snapshot provenance

Built {date.today().isoformat()} from LWSv1 commit `{_git_commit()}`, by `thesis/scripts/build_snapshot.py`.

This is a one-time frozen snapshot, not a live view of the pipeline - see the "Existing Data" section of
`thesis/research_questions_and_analysis_plan.md` for why, and what that means if the pipeline changes later.

## Pinned parameters

| parameter | value |
| --- | --- |
| `on_target_threshold_dva` | {ON_TARGET_THRESHOLD_DVA} |
| `visit_merging_time_threshold` | {VISIT_MERGING_TIME_THRESHOLD} |
| `identification_actions` | {[a.name for a in IDENTIFICATION_ACTIONS]} |
| `min_gaze_coverage` | {MIN_GAZE_COVERAGE} |
| `min_fixation_rate` | {MIN_FIXATION_RATE} |
| `min_ms_before_trial_end` (LWS only, live from pipeline.config, not pinned) | {pcfg.DEFAULT_MIN_MS_BEFORE_TRIAL_END} |
| `min_fixations_from_strip` (LWS only, live from pipeline.config, not pinned) | {pcfg.DEFAULT_MIN_FIXATIONS_FROM_STRIP} |
| `drop_bad_eye` | True |
| `drop_outliers` | False (outlier-flagged events are kept in; filter via `is_outlier`/`outlier_reasons` yourself) |

`is_lws`/`is_target_return`/`is_identification` do not depend on trial validity (event-level and trial-level
criteria are decoupled, CODE_REVIEW.md L8) - they include visits from invalid trials. Use `metadata.is_valid_trial`
yourself if you want to exclude those.

## Row counts

| table | rows |
| --- | --- |
| icons | {len(data.icons)} |
| eye_movements | {len(data.eye_movements)} |
| identifications | {len(data.identifications)} |
| visits | {len(visits)} |
| metadata | {len(metadata)} |

`is_lws`: {int(visits["is_lws"].sum())} visits. `is_target_return`: {int(visits["is_target_return"].sum())} visits.
`is_identification`: {int(visits["is_identification"].sum())} visits.
`is_valid_trial`: {int(metadata["is_valid_trial"].sum())}/{len(metadata)} trials.

To regenerate: re-run `python thesis/scripts/build_snapshot.py` from the repo root, in the main checkout's venv.
"""
    with open(os.path.join(OUTPUT_DIR, "PROVENANCE.md"), "w", encoding="utf-8") as f:
        f.write(provenance)

    print(f"Snapshot written to {os.path.abspath(OUTPUT_DIR)}")
    print(provenance)


if __name__ == "__main__":
    build()
