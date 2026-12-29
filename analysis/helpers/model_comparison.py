"""Compare a flat (`(1|subject)`) mixed model against its flat+random-slope counterpart: convergence,
runtime, and per-term significance/sign flips. Built on the metrics dicts already returned by
`r_bridge.py::glmer_metrics()` / `gam_metrics()`, so it works directly on what every notebook already has -
no new fitting or R-side calls here.

Used both inline in each notebook's own comparison cell and by `analysis/reports/build_random_slopes_report.py`,
so the diff logic (what counts as a "significance flip") is written once and shared.
"""
from typing import Any, Optional

import pandas as pd

SIGNIFICANCE_ALPHA = 0.05


def _runtime_delta(flat: dict, slope: dict) -> Optional[float]:
    if "fit_seconds" not in flat or "fit_seconds" not in slope:
        return None
    return slope["fit_seconds"] - flat["fit_seconds"]


def summarize_glmm_comparison(flat: dict, slope: dict) -> dict[str, Any]:
    """Compare two `glmer_metrics()` dicts (flat vs. flat+slope) fit on the same fixed-effects formula, so
    their coefficient tables share the same terms - merged on `term` (inner join)."""
    term_diff = flat["coefficients"].merge(slope["coefficients"], on="term", suffixes=("_flat", "_slope"))
    term_diff["sign_flip"] = (term_diff["estimate_flat"] > 0) != (term_diff["estimate_slope"] > 0)
    term_diff["significance_flip"] = (term_diff["prz_flat"] < SIGNIFICANCE_ALPHA) != (term_diff["prz_slope"] < SIGNIFICANCE_ALPHA)

    return {
        "aic_delta": slope["aic"] - flat["aic"],
        "bic_delta": slope["bic"] - flat["bic"],
        "runtime_delta_seconds": _runtime_delta(flat, slope),
        "flat_converged": flat["converged"],
        "slope_converged": slope["converged"],
        "flat_singular": flat["is_singular"],
        "slope_singular": slope["is_singular"],
        "term_diff": term_diff,
    }


def summarize_gam_comparison(flat: dict, slope: dict) -> dict[str, Any]:
    """Compare two `gam_metrics()` dicts (flat vs. flat+slope). The flat+slope model has extra by-subject
    factor-smooth terms (`bs="fs"`) absent from the flat model - those are reported separately as
    `added_terms` rather than forced into the term-by-term diff, which only covers terms present in both."""
    shared_terms = set(flat["smooth_terms"]["term"]) & set(slope["smooth_terms"]["term"])
    flat_shared = flat["smooth_terms"][flat["smooth_terms"]["term"].isin(shared_terms)]
    slope_shared = slope["smooth_terms"][slope["smooth_terms"]["term"].isin(shared_terms)]
    term_diff = flat_shared.merge(slope_shared, on="term", suffixes=("_flat", "_slope"))
    term_diff["significance_flip"] = (
        (term_diff["p-value_flat"] < SIGNIFICANCE_ALPHA) != (term_diff["p-value_slope"] < SIGNIFICANCE_ALPHA)
    )

    return {
        "aic_delta": slope["aic"] - flat["aic"],
        "bic_delta": slope["bic"] - flat["bic"],
        "dev_expl_delta": slope["dev_expl"] - flat["dev_expl"],
        "runtime_delta_seconds": _runtime_delta(flat, slope),
        "term_diff": term_diff,
        "added_terms": sorted(set(slope["smooth_terms"]["term"]) - shared_terms),
    }
