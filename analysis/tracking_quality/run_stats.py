"""
Step 3 of the eye-tracking quality check: start-vs-end equivalence tests, variance components and trends.

Run from the repo root, after `build` and `accuracy`: `python -m analysis.tracking_quality.run_stats`

Dominant eye only. A difference is always end minus start, so positive means worse. The primary inference is on
per-subject differences (one value per subject); the mixed models in `analysis/R/tracking_quality_*.R` add trends.
Writes one CSV per table to `OUTPUT_DIR/stats`.
"""
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config as cnfg
from analysis.helpers.r_bridge import setup_rpy2, source_r, to_r_dataframe
from analysis.tracking_quality.build import OUTPUT_DIR

STATS_DIR = os.path.join(OUTPUT_DIR, "stats")
R_DIR = os.path.join("analysis", "R")
MARGINS = {"loss_other": 2.0, "loss_total": 2.0, "precision_rms": 0.05, "offset_icon": 0.25, "offset_mark": 0.25}
DESCRIPTIVE = ["loss_blink", "distance_cm", "disparity_size"]     # no margin was set for these
N_BOOT = 10_000
MIN_BIN_SAMPLES = 500       # drops the partial last bin of a trial (a full 1 s bin holds 600 samples)
TRIAL_SECONDS = 20          # nominal trial length; few trials run longer, so later bins are not comparable
BAD_TRIAL_LOSS = 20.0       # the pipeline excludes trials with less than 80% gaze coverage
SCREEN_CENTER = (cnfg.TOBII_MONITOR.width / 2, cnfg.TOBII_MONITOR.height / 2)

CONDITIONS = {      # question -> (start label, end label)
    "trial": ("first 5 s", "last 5 s"),
    "block": ("trials 1-2", "trials 9-10"),
    "experiment": ("block 1", "block 6"),
}


def load() -> Dict[str, pd.DataFrame]:
    tables = {n: pd.read_pickle(os.path.join(OUTPUT_DIR, f"{n}.pkl"))
              for n in ("windows", "bins", "icon_offsets", "mark_offsets")}
    tables = {n: df.loc[df["is_dominant"]].copy() for n, df in tables.items()}
    windows = tables["windows"]
    windows["disparity_size"] = np.hypot(windows["disparity_x"], windows["disparity_y"])
    offsets = tables["icon_offsets"]
    offsets["offset_icon"] = np.hypot(offsets["dx"], offsets["dy"])
    marks = tables["mark_offsets"]
    marks = marks.loc[marks["is_first_on_target"]].rename(columns={"distance": "offset_mark"})
    duration = windows.loc[windows["window"] == "whole", ["subject", "trial", "trial_duration"]]
    tables["mark_offsets"] = marks.merge(duration, on=["subject", "trial"], how="left")
    return tables


def _condition_rows(tables: Dict[str, pd.DataFrame], question: str, measure: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of the start and of the end condition of `question` for `measure`."""
    if measure == "offset_mark":
        rows = tables["mark_offsets"]
        if question == "trial":
            return rows[rows["press_time"] < 5000], rows[rows["press_time"] >= rows["trial_duration"] - 5000]
    elif measure == "offset_icon":
        rows = tables["icon_offsets"]
        if question == "trial":
            blocks = rows[rows["level"] == "block"]
            return blocks[blocks["window"] == "first"], blocks[blocks["window"] == "last"]
        rows = rows[rows["window"] == "whole"]
        if question == "block":
            pairs = rows[rows["level"] == "pair"]
            return pairs[pairs["trial_pair"] == 1], pairs[pairs["trial_pair"] == 5]
        rows = rows[rows["level"] == "block"]
    else:
        rows = tables["windows"]
        if question == "trial":
            return rows[rows["window"] == "first"], rows[rows["window"] == "last"]
        rows = rows[rows["window"] == "whole"]

    if question == "block":
        return rows[rows["trial_in_block"] <= 2], rows[rows["trial_in_block"] >= 9]
    return rows[rows["block"] == 1], rows[rows["block"] == 6]


def subject_differences(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (question, measure, subject): the start and end values and their difference."""
    results = []
    for question in CONDITIONS:
        for measure in list(MARGINS) + DESCRIPTIVE:
            if measure in DESCRIPTIVE and measure not in tables["windows"]:
                continue
            start, end = _condition_rows(tables, question, measure)
            stat = "median" if measure == "offset_mark" else "mean"
            pair = pd.concat(
                {"start": start.groupby("subject")[measure].agg(stat), "end": end.groupby("subject")[measure].agg(stat)},
                axis=1,
            ).dropna()
            results.append(pair.assign(question=question, measure=measure, diff=pair["end"] - pair["start"]))
    return pd.concat(results).reset_index()


def equivalence(differences: np.ndarray, margin: float, seed: int = 0) -> dict:
    """
    Mean paired difference with t and bootstrap intervals. TOST at alpha = .05 is the same as asking whether the
    90% interval lies inside +/- margin; `smallest_margin` is the tightest margin at which that still holds.
    """
    n, mean = len(differences), float(np.mean(differences))
    sem = float(np.std(differences, ddof=1) / np.sqrt(n))
    low90, high90 = stats.t.interval(0.90, n - 1, loc=mean, scale=sem)
    low95, high95 = stats.t.interval(0.95, n - 1, loc=mean, scale=sem)
    rng = np.random.default_rng(seed)
    boot = rng.choice(differences, (N_BOOT, n)).mean(axis=1)
    boot_low, boot_high = np.percentile(boot, [5, 95])
    smallest = max(abs(low90), abs(high90))
    res = {
        "n": n, "mean_diff": mean, "low90": low90, "high90": high90, "low95": low95, "high95": high95,
        "boot_low90": boot_low, "boot_high90": boot_high,
        "differs_from_zero": bool(low95 > 0 or high95 < 0), "smallest_margin": smallest,
    }
    if np.isnan(margin):
        return {**res, "margin": np.nan, "verdict": "no margin", "boot_agrees": True, "subjects_over_margin": np.nan}

    def verdict(low: float, high: float) -> str:
        if max(abs(low), abs(high)) < margin:
            return "equivalent"
        return "equivalent at double" if max(abs(low), abs(high)) < 2 * margin else "not equivalent"

    return {
        **res, "margin": margin, "verdict": verdict(low90, high90),
        "boot_agrees": verdict(low90, high90) == verdict(boot_low, boot_high),
        "subjects_over_margin": int(np.sum(np.abs(differences) > margin)),
    }


def contrasts(differences: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (question, measure), group in differences.groupby(["question", "measure"], sort=False):
        start_label, end_label = CONDITIONS[question]
        rows.append({
            "question": question, "measure": measure, "start_label": start_label, "end_label": end_label,
            "start_mean": group["start"].mean(), "end_mean": group["end"].mean(),
            **equivalence(group["diff"].to_numpy(), MARGINS.get(measure, np.nan)),
        })
    return pd.DataFrame(rows)


def _from_r(name: str) -> pd.DataFrame:
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    with (ro.default_converter + pandas2ri.converter).context():
        return ro.conversion.get_conversion().rpy2py(ro.globalenv[name]).reset_index(drop=True)


def _fit(data: pd.DataFrame, script: str, outputs: Tuple[str, ...], measure: str) -> list:
    to_r_dataframe(data.assign(subject=data["subject"].astype(str)), build_trial_uid=False)
    source_r(os.path.join(R_DIR, script))
    return [_from_r(name).assign(measure=measure) for name in outputs]


def _model_data(tables: Dict[str, pd.DataFrame], measure: str) -> pd.DataFrame:
    """Trial-level rows (subject, block, trial_in_block, ecc, y); the icon offset is too noisy below block level."""
    windows = tables["windows"].loc[lambda df: df["window"] == "whole"].copy()
    px2deg = pd.read_pickle(os.path.join(cnfg.OUTPUT_PATH, "metadata.pkl")).groupby("subject")["px2deg"].first()
    windows["ecc"] = np.hypot(
        windows["gaze_x"] - SCREEN_CENTER[0], windows["gaze_y"] - SCREEN_CENTER[1]
    ) * windows["subject"].map(px2deg)
    columns = ["subject", "block", "trial_in_block", "ecc"]
    return windows[columns + [measure]].rename(columns={measure: "y"}).dropna()


def mixed_models(tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    variance, trends = [], []
    for measure in ("loss_other", "loss_total", "precision_rms", "distance_cm"):
        v, t = _fit(_model_data(tables, measure), "tracking_quality_glmm.R", ("variance", "trends"), measure)
        variance.append(v)
        trends.append(t)
    return pd.concat(variance, ignore_index=True), pd.concat(trends, ignore_index=True)


def time_courses(tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    bins = tables["bins"].loc[lambda df: (df["n_samples"] >= MIN_BIN_SAMPLES) & (df["bin"] < TRIAL_SECONDS)]
    bins = bins.assign(t=bins["bin"] + 0.5)
    curves, slopes = [], []
    for measure in ("loss_other", "loss_total", "precision_rms", "distance_cm"):
        data = bins[["subject", "t", measure]].rename(columns={measure: "y"}).dropna()
        curve, slope = _fit(data, "tracking_quality_gam.R", ("curve", "slope"), measure)
        curves.append(curve)
        slopes.append(slope)
    return pd.concat(curves, ignore_index=True), pd.concat(slopes, ignore_index=True)


def design_limits(trends: pd.DataFrame, slopes: pd.DataFrame) -> pd.DataFrame:
    """
    How long each unit could run before the change since its start might reach the margin, taking the worse end of
    the slope's 95% interval. An extrapolation that assumes the change stays linear.
    """
    units = {"seconds per trial": slopes, "trials per block": trends[trends["term"] == "trial_c"],
             "blocks per experiment": trends[trends["term"] == "block_c"]}
    rows = []
    for unit, table in units.items():
        for _, row in table[table["measure"].isin(MARGINS)].iterrows():
            worst = row["estimate"] + 1.96 * row["se"]
            margin = MARGINS[row["measure"]]
            rows.append({
                "unit": unit, "measure": row["measure"], "slope": row["estimate"], "worst_slope": worst,
                "limit_at_margin": margin / worst if worst > 0 else np.inf,
            })
    return pd.DataFrame(rows)


def between_subject_quality(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    whole = tables["windows"].loc[lambda df: df["window"] == "whole"]
    return whole.groupby("subject").agg(
        trials=("trial", "size"), loss_total=("loss_total", "median"), precision_rms=("precision_rms", "median"),
        bad_trials=("loss_total", lambda loss: int((loss > BAD_TRIAL_LOSS).sum())),
    ).reset_index()


def run(save: bool = True) -> Dict[str, pd.DataFrame]:
    tables = load()
    differences = subject_differences(tables)
    setup_rpy2()
    variance, trends = mixed_models(tables)
    curves, slopes = time_courses(tables)
    results = {
        "subject_differences": differences, "contrasts": contrasts(differences), "variance": variance,
        "trends": trends, "time_courses": curves, "time_slopes": slopes,
        "design_limits": design_limits(trends, slopes), "subjects": between_subject_quality(tables),
    }
    if save:
        os.makedirs(STATS_DIR, exist_ok=True)
        for name, table in results.items():
            table.to_csv(os.path.join(STATS_DIR, f"{name}.csv"), index=False)
    return results


if __name__ == "__main__":
    run()
