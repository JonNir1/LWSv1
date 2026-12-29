"""
Build the per-trial eye-tracking quality tables from the raw gaze files and the stage-1 pickles.

Run from the repo root: `python -m analysis.tracking_quality.build`

Both tables hold one row per (subject, trial, eye, segment). `bins` has 1 s bins from trial onset; `windows` has the
first and last 5 s (the last counted back from trial end) and the whole trial. Disparity is a property of both eyes,
so it repeats across the two eye rows. Positions are in px, angles in degrees, head measures in cm.
"""
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import config as cnfg
from analysis.tracking_quality import metrics
from analysis.tracking_quality.raw_samples import EYES, load_subject_samples

BIN_MS = 1000
WINDOW_MS = 5000
SUBJECT_DIR_PATTERN = re.compile(r"v5-(\d+)-1")      # main experiment only: no demos or bad recordings
OUTPUT_DIR = os.path.join(cnfg.OUTPUT_PATH, "tracking_quality")
_KEYS = ["subject", "block", "trial", "trial_in_block", "eye", "is_dominant", "trial_duration"]


def window_masks(t: np.ndarray, duration: float) -> Dict[str, np.ndarray]:
    """The first and last `WINDOW_MS` of a trial, and all of it. The two overlap in trials shorter than twice that."""
    return {"first": t < WINDOW_MS, "last": t >= duration - WINDOW_MS, "whole": np.ones(len(t), dtype=bool)}


def _nan_stat(values: np.ndarray, stat) -> float:
    finite = values[np.isfinite(values)]
    return float(stat(finite)) if len(finite) else np.nan


def _prepare_trial(trial: pd.DataFrame, fixations: pd.DataFrame, sample_ms: float) -> pd.DataFrame:
    """Add the columns that must be computed on the whole trial before it is cut into segments."""
    trial = trial.copy()
    for eye in EYES:
        trial[f"{eye}_valid"] = trial[f"{eye}_x"].notna() & trial[f"{eye}_y"].notna()
        fixs = fixations.loc[fixations["eye"] == eye].sort_values("start_time")
        trial[f"{eye}_fix"] = metrics.fixation_ids(
            trial["t"].to_numpy(), fixs["start_time"].to_numpy(), fixs["end_time"].to_numpy()
        )
    left, right = (trial[f"{eye}_valid"].to_numpy() for eye in EYES)
    trial["blink"] = metrics.blink_mask(left, right, sample_ms)
    trial["missing"] = metrics.missing_before(trial["hw_time"].to_numpy(), sample_ms * 1000)
    return trial


def _measure(segment: pd.DataFrame, eye: str, px2deg: float) -> Dict[str, float]:
    valid = segment[f"{eye}_valid"].to_numpy()
    total, blink, other = metrics.loss_percentages(valid, segment["blink"].to_numpy())
    x, y = segment[f"{eye}_x"].to_numpy(), segment[f"{eye}_y"].to_numpy()
    usable = valid & ~segment["marker_visible"].to_numpy()
    rms, sd = metrics.segment_precision(x * px2deg, y * px2deg, segment[f"{eye}_fix"].to_numpy(), usable)
    (left_x, left_y), (right_x, right_y) = (
        (segment[f"{e}_x"].to_numpy(), segment[f"{e}_y"].to_numpy()) for e in EYES
    )
    missing = int(segment["missing"].sum())
    res = {
        "n_samples": len(segment),
        "loss_total": total, "loss_blink": blink, "loss_other": other,
        "precision_rms": rms, "precision_sd": sd,
        "disparity_x": _nan_stat((left_x - right_x) * px2deg, np.median),
        "disparity_y": _nan_stat((left_y - right_y) * px2deg, np.median),
        "n_dropped": missing,
        "dropped_percent": 100 * missing / (missing + len(segment)),
        "gaze_x": _nan_stat(x, np.mean), "gaze_y": _nan_stat(y, np.mean),
        "marker_visible": float(segment["marker_visible"].mean()),
    }
    for name in ("pupil", "distance_cm", "head_x_cm", "head_y_cm", "trackbox_offset"):
        res[name] = _nan_stat(segment[f"{eye}_{name}"].to_numpy(dtype=float), np.median)
    return res


def summarize_subject(
        samples: pd.DataFrame, fixations: pd.DataFrame, metadata: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(bins, windows) for one subject. `fixations` and `metadata` are that subject's stage-1 rows."""
    subject = metadata["subject"].iloc[0]
    dominant_eye = str(metadata["dominant_eye"].iloc[0]).lower()
    px2deg = float(metadata["px2deg"].iloc[0])
    sample_ms = float(np.median(np.diff(samples["hw_time"]))) / 1000
    first_trial_of_block = samples.groupby("block")["trial"].min()
    fixations_by_trial = dict(tuple(fixations.groupby("trial")))

    bins: List[dict] = []
    windows: List[dict] = []
    for trial_num, trial in samples.groupby("trial"):
        trial = _prepare_trial(trial, fixations_by_trial.get(trial_num, fixations.iloc[:0]), sample_ms)
        block = int(trial["block"].iloc[0])
        duration = float(trial["trial_duration"].iloc[0])
        t = trial["t"].to_numpy()
        keys = {
            "subject": subject, "block": block, "trial": trial_num,
            "trial_in_block": int(trial_num - first_trial_of_block[block] + 1), "trial_duration": duration,
        }
        for eye in EYES:
            eye_keys = {**keys, "eye": eye, "is_dominant": eye == dominant_eye}
            for number, segment in trial.groupby((t // BIN_MS).astype(int)):
                bins.append({**eye_keys, "bin": number, **_measure(segment, eye, px2deg)})
            for name, mask in window_masks(t, duration).items():
                windows.append({**eye_keys, "window": name, **_measure(trial.loc[mask], eye, px2deg)})
    return (
        pd.DataFrame(bins).set_index(_KEYS + ["bin"]).reset_index(),
        pd.DataFrame(windows).set_index(_KEYS + ["window"]).reset_index(),
    )


def coverage_mismatch(windows: pd.DataFrame, metadata: pd.DataFrame) -> pd.Series:
    """Per trial, the absolute gap between dominant-eye data kept here and the pipeline's `gaze_coverage`."""
    whole = windows.loc[(windows["window"] == "whole") & windows["is_dominant"]]
    kept = 100 - whole.set_index(["subject", "trial"])["loss_total"]
    expected = metadata.set_index(["subject", "trial"])["gaze_coverage"]
    return (kept - expected.reindex(kept.index)).abs()


def build(subject_dirs: List[str] = None, save: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_pickle(os.path.join(cnfg.OUTPUT_PATH, "metadata.pkl"))
    events = pd.read_pickle(os.path.join(cnfg.OUTPUT_PATH, "eye_movements.pkl"))
    fixations = events.loc[events["event_type"] == "FIXATION", ["subject", "trial", "eye", "start_time", "end_time"]]
    subject_dirs = subject_dirs or sorted(
        d for d in os.listdir(cnfg.RAW_DATA_PATH) if SUBJECT_DIR_PATTERN.fullmatch(d)
    )

    tables = []
    for name in tqdm(subject_dirs, desc="Subjects"):
        subject = int(SUBJECT_DIR_PATTERN.fullmatch(name).group(1))
        prefix = os.path.join(cnfg.RAW_DATA_PATH, name, name)
        samples = load_subject_samples(f"{prefix}-GazeData.txt", f"{prefix}-TriggerLog.txt")
        tables.append(summarize_subject(
            samples,
            fixations.loc[fixations["subject"] == subject],
            metadata.loc[metadata["subject"] == subject],
        ))
    bins, windows = (pd.concat(part, ignore_index=True) for part in zip(*tables))

    gap = coverage_mismatch(windows, metadata)
    print(f"gaze-coverage check: {len(gap)} trials, max gap {gap.max():.4f}, unmatched {int(gap.isna().sum())}")
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        bins.to_pickle(os.path.join(OUTPUT_DIR, "bins.pkl"))
        windows.to_pickle(os.path.join(OUTPUT_DIR, "windows.pkl"))
    return bins, windows


if __name__ == "__main__":
    build(subject_dirs=sys.argv[1:] or None, save=not sys.argv[1:])
