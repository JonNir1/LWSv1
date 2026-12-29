import pandas as pd
import pytest

from analysis.helpers.model_comparison import summarize_gam_comparison, summarize_glmm_comparison


def _glmm_metrics(estimates: dict[str, float], pvalues: dict[str, float], **extra) -> dict:
    terms = list(estimates)
    coefficients = pd.DataFrame({
        "term": terms,
        "estimate": [estimates[t] for t in terms],
        "prz": [pvalues[t] for t in terms],
    })
    return {
        "aic": 100.0, "bic": 110.0, "converged": True, "is_singular": False,
        "coefficients": coefficients, **extra,
    }


class TestSummarizeGlmmComparison:
    def test_no_flips_when_estimates_and_significance_agree(self):
        flat = _glmm_metrics({"log_r": -0.14, "sin_theta": 0.05}, {"log_r": 0.01, "sin_theta": 0.5})
        slope = _glmm_metrics({"log_r": -0.15, "sin_theta": 0.06}, {"log_r": 0.02, "sin_theta": 0.4}, aic=105.0, bic=120.0)

        result = summarize_glmm_comparison(flat, slope)

        assert not result["term_diff"]["sign_flip"].any()
        assert not result["term_diff"]["significance_flip"].any()
        assert result["aic_delta"] == 5.0
        assert result["bic_delta"] == 10.0

    def test_detects_sign_flip(self):
        flat = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01})
        slope = _glmm_metrics({"log_r": 0.03}, {"log_r": 0.01})

        result = summarize_glmm_comparison(flat, slope)

        assert result["term_diff"]["sign_flip"].iloc[0]

    def test_detects_significance_flip(self):
        flat = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01})
        slope = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.20})

        result = summarize_glmm_comparison(flat, slope)

        assert result["term_diff"]["significance_flip"].iloc[0]

    def test_runtime_delta_none_when_fit_seconds_missing(self):
        flat = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01})
        slope = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01})

        result = summarize_glmm_comparison(flat, slope)

        assert result["runtime_delta_seconds"] is None

    def test_runtime_delta_computed_when_present(self):
        flat = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01}, fit_seconds=10.0)
        slope = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01}, fit_seconds=45.0)

        result = summarize_glmm_comparison(flat, slope)

        assert result["runtime_delta_seconds"] == 35.0

    def test_carries_convergence_and_singularity_flags(self):
        flat = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01})
        slope = _glmm_metrics({"log_r": -0.14}, {"log_r": 0.01}, converged=False, is_singular=True)

        result = summarize_glmm_comparison(flat, slope)

        assert result["flat_converged"] is True
        assert result["slope_converged"] is False
        assert result["flat_singular"] is False
        assert result["slope_singular"] is True


def _gam_metrics(terms: dict[str, float], **extra) -> dict:
    smooth_terms = pd.DataFrame({
        "term": list(terms),
        "p-value": list(terms.values()),
    })
    return {"aic": 100.0, "bic": 110.0, "dev_expl": 0.05, "smooth_terms": smooth_terms, **extra}


class TestSummarizeGamComparison:
    def test_added_terms_excluded_from_diff_but_reported(self):
        flat = _gam_metrics({"s(r)": 0.01, "s(theta)": 0.5})
        slope = _gam_metrics({"s(r)": 0.02, "s(theta)": 0.4, "s(r,subject)": 0.001})

        result = summarize_gam_comparison(flat, slope)

        assert set(result["term_diff"]["term"]) == {"s(r)", "s(theta)"}
        assert result["added_terms"] == ["s(r,subject)"]

    def test_detects_significance_flip(self):
        flat = _gam_metrics({"s(r)": 0.01})
        slope = _gam_metrics({"s(r)": 0.20})

        result = summarize_gam_comparison(flat, slope)

        assert result["term_diff"]["significance_flip"].iloc[0]

    def test_dev_expl_and_aic_deltas(self):
        flat = _gam_metrics({"s(r)": 0.01}, aic=100.0, dev_expl=0.03)
        slope = _gam_metrics({"s(r)": 0.01}, aic=95.0, dev_expl=0.10)

        result = summarize_gam_comparison(flat, slope)

        assert result["aic_delta"] == -5.0
        assert result["dev_expl_delta"] == pytest.approx(0.07)
