"""Build the consolidated random-slopes comparison report.

Loads every model family's cache directly (no refitting - every fit in this rollout was run ahead of time
via detached processes, see `plans.md`'s standing rule on long-running fits) and renders one section per
family: formula, convergence/singularity, runtime delta, and the per-term significance-flip table
(frequentist via `analysis/helpers/model_comparison.py`), or posterior summary + sampling diagnostics
(Bayesian, via `arviz`). A family whose cache isn't populated yet is rendered as "not yet available" rather
than triggering a fit - this script never fits anything itself.

Run from repo root once every notebook's caches are populated:
    PYTHONPATH=. <venv>/python.exe analysis/reports/build_random_slopes_report.py
"""
import os
import pickle
from datetime import datetime
from typing import Any, Optional

import arviz as az
import pandas as pd

from analysis.helpers.model_comparison import summarize_gam_comparison, summarize_glmm_comparison

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(REPO_ROOT, "analysis", "R", "_cache")
OUTPUT_PATH = os.path.join(REPO_ROOT, "analysis", "reports", "random_slopes_comparison.html")

GLMM_FAMILIES = [
    {"title": "Hit Rate: angle &times; trial_category &times; target_category", "cache": "hit_rate_glmm.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "Spatial Eccentricity: log-linear robustness check", "cache": "spatial_eccentricity_glmm.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "Stimulus Features: trial_category &times; target_category &times; angle", "cache": "stimulus_features_glmm.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "SSM/AB Q6: hit_category + miss_category", "cache": "ssm_category_pair_glmm.pkl", "flat": "model_flat", "slope": "model_flat_slope"},
    {"title": "SSM/AB Q5: same_exemplar_as_last_hit + trial_category", "cache": "ssm_same_exemplar_glmm.pkl", "flat": "model_flat", "slope": "model_flat_slope"},
    {"title": "SSM/AB Q1: any_prior_hit", "cache": "ssm_effect_glmm.pkl", "flat": "m1_flat", "slope": "m1_flat_slope"},
    {"title": "SSM/AB Q3: any_prior_hit &times; trial_category", "cache": "ssm_effect_glmm.pkl", "flat": "m3_flat", "slope": "m3_flat_slope"},
    {"title": "SSM/AB Q4: any_prior_hit &times; target_category", "cache": "ssm_effect_glmm.pkl", "flat": "m4_flat", "slope": "m4_flat_slope"},
]

GAM_FAMILIES = [
    {"title": "Spatial Cartesian: te(x, y)", "cache": "spatial_cartesian.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "Spatial Polar: s(r) + s(theta)", "cache": "spatial_polar.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "Time in Trial: s(start_time)", "cache": "time_in_trial.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "Time on Task: s(trial)", "cache": "time_on_task.pkl", "flat": "metrics_flat", "slope": "metrics_flat_slope"},
    {"title": "SSM/AB Q2: s(time_since_recent_find)", "cache": "ssm_temporal_dynamics_gam.pkl", "flat": "model_time_flat", "slope": "model_time_flat_slope"},
    {"title": "SSM/AB Q2: s(fixations_since_last_hit)", "cache": "ssm_temporal_dynamics_gam.pkl", "flat": "model_fix_flat", "slope": "model_fix_flat_slope"},
]

BAYES_FAMILIES = [
    {"title": "Spatial Eccentricity (Bayesian)", "flat": "spatial_eccentricity_bayes_flat", "slope": "spatial_eccentricity_bayes_flat_slope"},
    {"title": "SSM/AB Q1 (Bayesian)", "flat": "ssm_effect_bayes_m1_flat", "slope": "ssm_effect_bayes_m1_flat_slope"},
    {"title": "SSM/AB Q2 (Bayesian, time_since_recent_find)", "flat": "ssm_temporal_bayes_flat", "slope": "ssm_temporal_bayes_flat_slope"},
    {"title": "SSM/AB Q5 (Bayesian)", "flat": "ssm_same_exemplar_bayes_flat", "slope": "ssm_same_exemplar_bayes_flat_slope"},
    {"title": "SSM/AB Q6 (Bayesian)", "flat": "ssm_category_pair_bayes_flat", "slope": "ssm_category_pair_bayes_flat_slope"},
    {"title": "Stimulus Features (Bayesian, heaviest fit in this rollout)", "flat": None, "slope": "stimulus_features_bayes_flat_slope_full_maximal", "slope_fallback": "stimulus_features_bayes_flat_slope_main_effects"},
]

CSS = """
body { font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }
h1 { border-bottom: 2px solid #333; padding-bottom: 0.5rem; }
h2 { margin-top: 2.5rem; border-bottom: 1px solid #ccc; padding-bottom: 0.3rem; }
table { border-collapse: collapse; margin: 0.5rem 0 1rem; font-size: 0.85rem; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }
th { background: #f0f0f0; }
td:first-child, th:first-child { text-align: left; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; margin-right: 4px; }
.ok { background: #d4edda; color: #155724; }
.warn { background: #fff3cd; color: #856404; }
.bad { background: #f8d7da; color: #721c24; }
.missing { color: #999; font-style: italic; }
.flip { background: #fff3cd; }
"""


def _badge(ok: bool, label_true: str, label_false: str) -> str:
    cls = "ok" if ok else "bad"
    return f'<span class="badge {cls}">{label_true if ok else label_false}</span>'


def _load_pickle(cache_name: str) -> Optional[dict]:
    path = os.path.join(CACHE_DIR, cache_name)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["metrics"] if "metrics" in data else data


def _load_idata(name: str) -> Optional[Any]:
    path = os.path.join(CACHE_DIR, f"{name}_idata.nc")
    if not os.path.isfile(path):
        return None
    with az.rc_context({"data.load": "eager"}):
        return az.from_netcdf(path)


REFIT_NOTE = '<p class="missing">Random-effect SDs: not available - requires a re-fit (~9 hours).</p>'


def _random_effects_block(flat: dict, slope: dict) -> str:
    if "random_effects" not in flat or "random_effects" not in slope:
        return REFIT_NOTE
    blocks = []
    for label, m in (("flat", flat), ("flat+slope", slope)):
        re = m["random_effects"].copy()
        re["kind"] = re["var2"].map(lambda v: "correlation" if v else "SD")
        re = re.drop(columns="var2").rename(columns={"grp": "group", "var1": "term", "sd_or_corr": "value"})
        blocks.append(f"<p><b>Random effects, {label}:</b></p>{re[['group', 'term', 'kind', 'value']].style.format(precision=4, na_rep='').hide(axis='index').to_html()}")
    return "".join(blocks)


def render_glmm_family(title: str, cache_name: str, flat_key: str, slope_key: str) -> str:
    data = _load_pickle(cache_name)
    if data is None or flat_key not in data or slope_key not in data:
        return f'<h2>{title}</h2><p class="missing">Not yet available ({cache_name}).</p>'

    flat, slope = data[flat_key], data[slope_key]
    comparison = summarize_glmm_comparison(flat, slope)
    runtime = comparison["runtime_delta_seconds"]
    runtime_str = f"{runtime:.1f}s" if runtime is not None else "n/a"
    is_full_maximal = slope.get("is_full_maximal")
    fallback_note = "" if is_full_maximal is not False else ' <span class="badge warn">fell back to main-effects-only slope (timed out)</span>'

    term_diff = comparison["term_diff"][["term", "estimate_flat", "prz_flat", "estimate_slope", "prz_slope", "sign_flip", "significance_flip"]].copy()
    n_flips = int((term_diff["sign_flip"] | term_diff["significance_flip"]).sum())

    return f"""
    <h2>{title}{fallback_note}</h2>
    <p>
      {_badge(flat['converged'], 'flat: converged', 'flat: NOT converged')}
      {_badge(not flat['is_singular'], 'flat: not singular', 'flat: singular')}
      {_badge(slope['converged'], 'flat+slope: converged', 'flat+slope: NOT converged')}
      {_badge(not slope['is_singular'], 'flat+slope: not singular', 'flat+slope: singular')}
    </p>
    <p>AIC delta = {comparison['aic_delta']:.1f} &nbsp; BIC delta = {comparison['bic_delta']:.1f} &nbsp; runtime delta = {runtime_str} &nbsp;
       terms with a sign/significance flip: <b>{n_flips}</b> / {len(term_diff)}</p>
    {_random_effects_block(flat, slope)}
    {term_diff.style.apply(lambda row: ['background-color: #fff3cd' if (row['sign_flip'] or row['significance_flip']) else '' for _ in row], axis=1).format(precision=4).to_html()}
    """


def render_gam_family(title: str, cache_name: str, flat_key: str, slope_key: str) -> str:
    data = _load_pickle(cache_name)
    if data is None or flat_key not in data or slope_key not in data:
        return f'<h2>{title}</h2><p class="missing">Not yet available ({cache_name}).</p>'

    flat, slope = data[flat_key], data[slope_key]
    comparison = summarize_gam_comparison(flat, slope)
    runtime = comparison["runtime_delta_seconds"]
    runtime_str = f"{runtime:.1f}s" if runtime is not None else "n/a"
    term_diff = comparison["term_diff"]
    n_flips = int(term_diff["significance_flip"].sum()) if len(term_diff) else 0

    return f"""
    <h2>{title}</h2>
    <p>AIC delta = {comparison['aic_delta']:.1f} &nbsp; dev.expl delta = {comparison['dev_expl_delta']:.4f} &nbsp;
       runtime delta = {runtime_str} &nbsp; added by-subject slope terms: {comparison['added_terms']}</p>
    <p>terms with a significance flip: <b>{n_flips}</b> / {len(term_diff)}</p>
    {term_diff.style.apply(lambda row: ['background-color: #fff3cd' if row['significance_flip'] else '' for _ in row], axis=1).format(precision=4).to_html() if len(term_diff) else '<p class="missing">No shared terms to compare.</p>'}
    """


def render_bayes_family(title: str, flat_name: Optional[str], slope_name: str, slope_fallback: Optional[str] = None) -> str:
    slope_idata = _load_idata(slope_name)
    used_fallback = False
    if slope_idata is None and slope_fallback is not None:
        slope_idata = _load_idata(slope_fallback)
        used_fallback = slope_idata is not None
    flat_idata = _load_idata(flat_name) if flat_name else None

    if slope_idata is None:
        return f'<h2>{title}</h2><p class="missing">Not yet available.</p>'

    fallback_note = ' <span class="badge warn">full-maximal fit timed out, showing main-effects-only fallback</span>' if used_fallback else ""
    blocks = []
    for label, idata in (("flat", flat_idata), ("flat+slope", slope_idata)):
        if idata is None:
            blocks.append(f"<p><b>{label}:</b> <span class='missing'>not available</span></p>")
            continue
        n_div = int(idata.sample_stats["diverging"].sum())
        rate_div = float(idata.sample_stats["diverging"].data.mean())
        # population-level terms + group-level SDs; not the per-subject/per-trial deviations (names containing "|" without "_sigma")
        shown = [v for v in idata.posterior.data_vars if "|" not in v or v.endswith("_sigma")]
        summary = az.summary(idata, var_names=shown)
        n_high_rhat = int((summary["r_hat"] > 1.01).sum())
        blocks.append(f"""
        <p><b>{label}:</b>
          {_badge(rate_div <= 0.001, f'{n_div} divergences', f'{n_div} divergences ({100*rate_div:.2f}%)')}
          {_badge(n_high_rhat == 0, 'all R-hat &le; 1.01', f'{n_high_rhat} terms with R-hat &gt; 1.01')}
        </p>
        {summary.style.format(precision=4).to_html()}
        """)

    return f"<h2>{title}{fallback_note}</h2>" + "\n".join(blocks)


def main():
    sections = ["<h1>Random-Slopes Rollout: Intercept-Only vs. Intercept+Slope</h1>",
                f"<p>Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}. See <code>plans.md</code> for the full rollout plan and "
                "<code>CODE_REVIEW.md</code> for the M10 severity audit this supersedes.</p>"]

    sections.append("<h1>Frequentist GLMMs</h1>")
    for fam in GLMM_FAMILIES:
        sections.append(render_glmm_family(fam["title"], fam["cache"], fam["flat"], fam["slope"]))

    sections.append("<h1>Frequentist GAMs</h1>")
    for fam in GAM_FAMILIES:
        sections.append(render_gam_family(fam["title"], fam["cache"], fam["flat"], fam["slope"]))

    sections.append("<h1>Bayesian Companions</h1>")
    for fam in BAYES_FAMILIES:
        sections.append(render_bayes_family(fam["title"], fam.get("flat"), fam["slope"], fam.get("slope_fallback")))

    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Random-Slopes Comparison</title><style>{CSS}</style></head><body>{''.join(sections)}</body></html>"

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
