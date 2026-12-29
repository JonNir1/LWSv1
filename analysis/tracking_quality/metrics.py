"""Eye-tracking quality measures on arrays of consecutive gaze samples from one trial."""
from typing import Sequence, Tuple

import numpy as np

BLINK_MIN_MS, BLINK_MAX_MS = 50, 500
MIN_RMS_PAIRS = 2
MIN_SD_SAMPLES = 3


def _runs(mask: np.ndarray) -> Sequence[Tuple[int, int]]:
    """(start, stop) of every run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def blink_mask(left_valid: np.ndarray, right_valid: np.ndarray, sample_ms: float) -> np.ndarray:
    """Samples where both eyes are lost for a blink-like stretch (`BLINK_MIN_MS` to `BLINK_MAX_MS`)."""
    blink = np.zeros(len(left_valid), dtype=bool)
    for start, stop in _runs(~left_valid & ~right_valid):
        if BLINK_MIN_MS <= (stop - start) * sample_ms <= BLINK_MAX_MS:
            blink[start:stop] = True
    return blink


def loss_percentages(valid: np.ndarray, blink: np.ndarray) -> Tuple[float, float, float]:
    """(total, blink, other) percentage of samples with no valid gaze for one eye."""
    if len(valid) == 0:
        return np.nan, np.nan, np.nan
    total = 100 * np.mean(~valid)
    blinks = 100 * np.mean(~valid & blink)
    return total, blinks, total - blinks


def fixation_ids(t: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Index of the fixation (sorted by start) holding each sample time, or -1."""
    ids = np.searchsorted(starts, t, side="right") - 1
    if len(ends) == 0:
        return ids
    return np.where((ids >= 0) & (t <= ends[ids]), ids, -1)


def segment_precision(x: np.ndarray, y: np.ndarray, fix_ids: np.ndarray, usable: np.ndarray) -> Tuple[float, float]:
    """
    Median over fixations of the sample-to-sample RMS and of the SD, in the units of `x` and `y`.

    RMS uses only pairs of neighbouring samples that are both usable and in the same fixation, so no gap is bridged.
    """
    usable = usable & (fix_ids >= 0)
    pair = usable[1:] & usable[:-1] & (fix_ids[1:] == fix_ids[:-1])
    squared = np.diff(x)[pair] ** 2 + np.diff(y)[pair] ** 2
    pair_ids = fix_ids[1:][pair]
    rms = [
        np.sqrt(squared[pair_ids == i].mean())
        for i in np.unique(pair_ids) if np.sum(pair_ids == i) >= MIN_RMS_PAIRS
    ]
    sd = [
        np.sqrt(np.var(x[usable & (fix_ids == i)]) + np.var(y[usable & (fix_ids == i)]))
        for i in np.unique(fix_ids[usable]) if np.sum(fix_ids[usable] == i) >= MIN_SD_SAMPLES
    ]
    return (np.median(rms) if rms else np.nan), (np.median(sd) if sd else np.nan)


def missing_before(hw_time: np.ndarray, interval: float) -> np.ndarray:
    """Number of samples dropped immediately before each sample, judged from hardware timestamps."""
    steps = np.round(np.diff(hw_time, prepend=hw_time[:1] - interval) / interval)
    return np.clip(steps - 1, 0, None).astype(int)
