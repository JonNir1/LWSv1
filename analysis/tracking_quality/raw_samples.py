"""
One subject's raw gaze samples, with the head, timing and marker columns that stage 1 drops.

Parsing and trial splitting are imported from stage 1 rather than copied, so trial numbers and times match the
pipeline's tables. The stage-1 files are deliberately not edited: they are hashed into the subject-cache key.

Block numbers do *not* match stage 1: here they count block triggers in order. The trigger codes repeat across the
experiment, so stage 1's `block` column is wrong (CODE_REVIEW.md).
"""
from typing import Sequence

import numpy as np
import pandas as pd

import constants as cnst
from data_models.parse.triggers_and_gaze import (
    _ExperimentTriggerEnum as Trg,
    _is_between_triggers,
    _read_gaze,
    _read_triggers,
)

_BLOCK_CODES = [trg.value for trg in Trg if trg.name.startswith("BLOCK_")]
EYES = (cnst.LEFT_STR, cnst.RIGHT_STR)
_RAW_EYE_NAMES = {cnst.LEFT_STR: "LeftEye", cnst.RIGHT_STR: "RightEye"}
_HW_TIME = "HardwareTimestamp"                      # microseconds
_GAZE_MARKERS = [
    cnst.LEFT_X_STR, cnst.LEFT_Y_STR, cnst.LEFT_PUPIL_STR, cnst.RIGHT_X_STR, cnst.RIGHT_Y_STR, cnst.RIGHT_PUPIL_STR,
    f"{cnst.IMAGE_STR}_num", cnst.CONDITION_STR,
]


def marker_visible(times: Sequence[float], codes: Sequence[float]) -> np.ndarray:
    """
    True from each accepted mark (space) until it is confirmed or rejected, or to the end if it never is.

    `codes` holds the trigger code of each row (NaN where there is none), in time order.
    """
    visible = np.zeros(len(times), dtype=bool)
    shown = False
    for i, code in enumerate(np.asarray(codes, dtype=float)):
        if code == Trg.SPACE_ACT:
            shown = True
        elif code in (Trg.CONFIRM_ACT, Trg.NOT_CONFIRM_ACT):
            shown = False
        visible[i] = shown
    return visible


def load_subject_samples(gaze_path: str, triggers_path: str) -> pd.DataFrame:
    """
    One row per in-trial gaze sample: block, trial, `t` (ms from trial onset), `trial_duration`, `hw_time`,
    `marker_visible`, and per eye x, y (px), pupil, distance_cm, head_x_cm, head_y_cm and trackbox_offset.
    """
    gaze = _read_gaze(gaze_path)
    triggers = _read_triggers(triggers_path)[[cnst.TIME_STR, cnst.TRIGGER_STR]]
    merged = pd.merge(gaze, triggers, how="outer", on=[cnst.TIME_STR])

    codes = merged[cnst.TRIGGER_STR]
    merged[cnst.BLOCK_STR] = codes.isin(_BLOCK_CODES).cumsum()
    in_trial = _is_between_triggers(codes, Trg.STIMULUS_ON, Trg.STIMULUS_OFF).to_numpy()
    starts = in_trial & ~np.r_[False, in_trial[:-1]]
    merged = merged.loc[in_trial].assign(**{cnst.TRIAL_STR: np.cumsum(starts)[in_trial]})

    by_trial = merged.groupby(cnst.TRIAL_STR)[cnst.TIME_STR]
    onset = by_trial.transform("min")
    merged["t"] = merged[cnst.TIME_STR] - onset
    merged["trial_duration"] = by_trial.transform("max") - onset
    merged["marker_visible"] = np.concatenate([
        marker_visible(trial[cnst.TIME_STR], trial[cnst.TRIGGER_STR])
        for _, trial in merged.groupby(cnst.TRIAL_STR, sort=True)
    ])
    samples = merged.loc[merged[_GAZE_MARKERS].notna().any(axis=1)]    # drop trigger-only rows
    return _tidy(samples)


def _tidy(samples: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "block": samples[cnst.BLOCK_STR].astype(int),
        "trial": samples[cnst.TRIAL_STR].astype(int),
        "t": samples["t"].astype(float),
        "trial_duration": samples["trial_duration"].astype(float),
        "hw_time": samples[_HW_TIME].astype(float),
        "marker_visible": samples["marker_visible"].astype(bool),
    }
    for eye in EYES:
        raw = _RAW_EYE_NAMES[eye]
        columns[f"{eye}_x"] = samples[f"{eye}_x"]
        columns[f"{eye}_y"] = samples[f"{eye}_y"]
        columns[f"{eye}_pupil"] = samples[f"{eye}_pupil"]

        has_origin = samples[f"GazeOriginValidity{raw}"] == 1
        origin = {a: samples[f"GazeOriginPositionUser{a}{raw}"].where(has_origin) / 10 for a in "XYZ"}  # mm -> cm
        box = [samples[f"GazeOriginPositionTrackBox{a}{raw}"].where(has_origin) for a in "XYZ"]
        columns[f"{eye}_distance_cm"] = origin["Z"]
        columns[f"{eye}_head_x_cm"] = origin["X"]
        columns[f"{eye}_head_y_cm"] = origin["Y"]
        columns[f"{eye}_trackbox_offset"] = np.sqrt(sum((axis - 0.5) ** 2 for axis in box))
    return pd.DataFrame(columns).reset_index(drop=True)
