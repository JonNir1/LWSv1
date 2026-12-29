"""
Two indirect accuracy proxies; the recordings have no validation targets.

Run from the repo root: `python -m analysis.tracking_quality.accuracy`

* **Icon offset**: the shift that best moves a segment's fixations onto the icons actually shown. Searched within
  half the icon spacing, so larger errors are not detectable. Score surfaces add across trials, which pools them.
* **Marking offset**: gaze just before each space press (before the marker appears) minus the nearest target.

Offsets are gaze minus stimulus, in degrees.
"""
import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm

import config as cnfg
from analysis.tracking_quality.build import OUTPUT_DIR, SUBJECT_DIR_PATTERN, window_masks
from analysis.tracking_quality.raw_samples import EYES, load_subject_samples

SIGMA_PX = 25           # width of the fit kernel, close to the median fixation-to-icon distance (27 px)
SEARCH_PX = 38          # half the 76 px icon spacing
STEP_PX = 2
ARRAY_MARGIN_PX = 38    # fixations further than this outside the icon array are ignored
MARK_CAP_DEG = 2.0      # further than about one icon spacing from every target is not a mark of that target
MAX_PRESS_GAP_MS = 200  # a fixation ending longer before the press is not the one being marked


def shift_grid() -> np.ndarray:
    steps = np.arange(-SEARCH_PX, SEARCH_PX + 1, STEP_PX)
    return np.array([(dx, dy) for dx in steps for dy in steps], dtype=float)


def score_surface(fix_xy: np.ndarray, icon_xy: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """For each candidate gaze shift, how well the un-shifted fixations sit on icons (summed Gaussian kernel)."""
    if len(fix_xy) == 0:
        return np.zeros(len(shifts))
    moved = fix_xy[None, :, :] - shifts[:, None, :]
    distance, _ = cKDTree(icon_xy).query(moved.reshape(-1, 2))
    return np.exp(-0.5 * (distance / SIGMA_PX) ** 2).reshape(len(shifts), len(fix_xy)).sum(axis=1)


def best_shift(surface: np.ndarray, shifts: np.ndarray) -> Tuple[float, float, bool]:
    """(dx, dy, at_edge) of the best-scoring shift; NaN without data."""
    if not surface.any():
        return np.nan, np.nan, False
    dx, dy = shifts[int(np.argmax(surface))]
    return float(dx), float(dy), bool(max(abs(dx), abs(dy)) >= SEARCH_PX)


def overlaps_marker(starts: np.ndarray, ends: np.ndarray, t: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """True for each [start, end] interval holding any sample with the marker on screen."""
    count = np.r_[0, np.cumsum(visible)]
    return count[np.searchsorted(t, ends, side="right")] > count[np.searchsorted(t, starts, side="left")]


def mark_offsets(trial: pd.DataFrame, fixations: pd.DataFrame, targets: pd.DataFrame, px2deg: float) -> List[dict]:
    """
    One row per (space press, eye) in one trial. Gaze is the median of the marked fixation's samples before the
    press; `target` is the nearest one, and `is_first_on_target` flags the first mark within `MARK_CAP_DEG` of it.
    """
    t = trial["t"].to_numpy()
    visible = trial["marker_visible"].to_numpy()
    presses = t[visible & ~np.r_[False, visible[:-1]]]
    target_xy = targets[["x", "y"]].to_numpy(dtype=float)
    rows = []
    for eye in EYES:
        x, y = trial[f"{eye}_x"].to_numpy(), trial[f"{eye}_y"].to_numpy()
        fixs = fixations.loc[fixations["eye"] == eye].sort_values("start_time")
        seen = set()
        for press in presses:
            before = fixs.loc[(fixs["start_time"] < press) & (fixs["end_time"] >= press - MAX_PRESS_GAP_MS)]
            row = {"eye": eye, "press_time": press, "target": None, "dx": np.nan, "dy": np.nan,
                   "distance": np.nan, "is_first_on_target": False}
            rows.append(row)
            if before.empty:
                continue
            fix = before.iloc[-1]
            use = (t >= fix["start_time"]) & (t <= fix["end_time"]) & (t < press) & np.isfinite(x) & np.isfinite(y)
            if not use.any():
                continue
            gaze = np.array([np.median(x[use]), np.median(y[use])])
            nearest = int(np.argmin(np.linalg.norm(target_xy - gaze, axis=1)))
            dx, dy = (gaze - target_xy[nearest]) * px2deg
            row.update(target=targets["icon"].iloc[nearest], dx=dx, dy=dy, distance=float(np.hypot(dx, dy)))
            if row["distance"] <= MARK_CAP_DEG and row["target"] not in seen:
                row["is_first_on_target"] = True
                seen.add(row["target"])
    return rows


def _icon_offset_row(keys: dict, surface: np.ndarray, n: int, shifts: np.ndarray, px2deg: float) -> dict:
    dx, dy, at_edge = best_shift(surface, shifts)
    return {**keys, "n_fixations": n, "dx": dx * px2deg, "dy": dy * px2deg, "at_edge": at_edge}


def summarize_subject(
        samples: pd.DataFrame, fixations: pd.DataFrame, icons: pd.DataFrame, actions: pd.DataFrame,
        metadata: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(icon offsets, marking offsets) for one subject; the other tables are that subject's stage-1 rows."""
    subject = metadata["subject"].iloc[0]
    dominant_eye = str(metadata["dominant_eye"].iloc[0]).lower()
    px2deg = float(metadata["px2deg"].iloc[0])
    shifts = shift_grid()
    first_trial_of_block = samples.groupby("block")["trial"].min()
    fixations_by_trial = dict(tuple(fixations.groupby("trial")))
    icons_by_trial = dict(tuple(icons.groupby("trial")))

    offsets: List[dict] = []
    marks: List[dict] = []
    pooled = dict()     # (level, block, trial_pair, eye, window) -> [surface, n]; pair 0 is the whole block
    for trial_num, trial in samples.groupby("trial"):
        block = int(trial["block"].iloc[0])
        keys = {
            "subject": subject, "block": block, "trial": trial_num,
            "trial_in_block": int(trial_num - first_trial_of_block[block] + 1),
        }
        trial_fixations = fixations_by_trial.get(trial_num, fixations.iloc[:0])
        trial_icons = icons_by_trial[trial_num]
        for row in mark_offsets(trial, trial_fixations, trial_icons.loc[trial_icons["is_target"]], px2deg):
            marks.append({**keys, "is_dominant": row["eye"] == dominant_eye, **row})

        icon_xy = trial_icons[["x", "y"]].to_numpy(dtype=float)
        low, high = icon_xy.min(axis=0) - ARRAY_MARGIN_PX, icon_xy.max(axis=0) + ARRAY_MARGIN_PX
        for eye in EYES:
            fixs = trial_fixations.loc[trial_fixations["eye"] == eye]
            xy = fixs[["x", "y"]].to_numpy(dtype=float)
            starts, ends = fixs["start_time"].to_numpy(), fixs["end_time"].to_numpy()
            keep = np.all((xy >= low) & (xy <= high), axis=1) & ~overlaps_marker(
                starts, ends, trial["t"].to_numpy(), trial["marker_visible"].to_numpy()
            )
            masks = window_masks((starts + ends) / 2, float(trial["trial_duration"].iloc[0]))
            for window, mask in masks.items():
                surface, n = score_surface(xy[keep & mask], icon_xy, shifts), int((keep & mask).sum())
                eye_keys = {"eye": eye, "is_dominant": eye == dominant_eye, "window": window}
                offsets.append(_icon_offset_row({"level": "trial", **keys, **eye_keys}, surface, n, shifts, px2deg))
                pair = (keys["trial_in_block"] + 1) // 2     # trials 1-2 are pair 1, 9-10 are pair 5
                for group in (("block", block, 0), ("pair", block, pair)):
                    total = pooled.setdefault((*group, eye, window), [np.zeros(len(shifts)), 0])
                    total[0] += surface
                    total[1] += n

    for (level, block, pair, eye, window), (surface, n) in pooled.items():
        pooled_keys = {"level": level, "subject": subject, "block": block, "trial_pair": pair, "eye": eye,
                       "is_dominant": eye == dominant_eye, "window": window}
        offsets.append(_icon_offset_row(pooled_keys, surface, n, shifts, px2deg))

    marks = pd.DataFrame(marks)
    if not marks.empty:     # attach what the subject did with each mark
        marks = pd.merge_asof(
            marks.sort_values("press_time"),
            actions[["trial", "time", "action"]].astype({"time": float}).sort_values("time"),
            left_on="press_time", right_on="time", by="trial", direction="nearest", tolerance=50,
        ).drop(columns="time").sort_values(["trial", "eye", "press_time"], ignore_index=True)
    return pd.DataFrame(offsets), marks


def build(subject_dirs: List[str] = None, save: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tables = {n: pd.read_pickle(os.path.join(cnfg.OUTPUT_PATH, f"{n}.pkl"))
              for n in ("metadata", "eye_movements", "icons", "actions")}
    events = tables["eye_movements"]
    fixations = events.loc[
        events["event_type"] == "FIXATION", ["subject", "trial", "eye", "start_time", "end_time", "x", "y"]
    ]
    subject_dirs = subject_dirs or sorted(
        d for d in os.listdir(cnfg.RAW_DATA_PATH) if SUBJECT_DIR_PATTERN.fullmatch(d)
    )

    results = []
    for name in tqdm(subject_dirs, desc="Subjects"):
        subject = int(SUBJECT_DIR_PATTERN.fullmatch(name).group(1))
        prefix = os.path.join(cnfg.RAW_DATA_PATH, name, name)
        samples = load_subject_samples(f"{prefix}-GazeData.txt", f"{prefix}-TriggerLog.txt")
        own = {n: df.loc[df["subject"] == subject] for n, df in tables.items() if n != "eye_movements"}
        results.append(summarize_subject(
            samples, fixations.loc[fixations["subject"] == subject], own["icons"], own["actions"], own["metadata"],
        ))
    offsets, marks = (pd.concat(part, ignore_index=True) for part in zip(*results))

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        offsets.to_pickle(os.path.join(OUTPUT_DIR, "icon_offsets.pkl"))
        marks.to_pickle(os.path.join(OUTPUT_DIR, "mark_offsets.pkl"))
    return offsets, marks


if __name__ == "__main__":
    build(subject_dirs=sys.argv[1:] or None, save=not sys.argv[1:])
