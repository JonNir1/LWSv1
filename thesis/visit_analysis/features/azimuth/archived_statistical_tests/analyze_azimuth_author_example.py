"""Python implementation of the published base-R multistratum MANOVA.

Author model: cbind(cos(theta), sin(theta)) ~ CLASS + Error(0 + subject).
Source: doi:10.1111/2041-210x.70227, Real_Example_birds.R, lines 39-49.
R reference algorithms: stats/R/aov.R and stats/R/manova.R.

Replicate the orthogonal Error(0+subject) projection, then the sequential
CLASS hypothesis and default Pillai F approximation in each error stratum.
Keep both strata when unequal visit counts give a CLASS term in both.
This is not a mixed-effects fit or an equal-participant summary analysis.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh, qr
from scipy.linalg.lapack import dgeqrf, dormqr
from scipy.stats import f
import statsmodels
from statsmodels.multivariate.manova import MANOVA

from ..azimuth_components import GROUPS, read_visits
from .paths import parser


def error_strata(data, groups=GROUPS):
    """Apply Q-transpose from the subject-indicator QR, without forming Q."""
    subject_code, subjects = pd.factorize(data.subject, sort=True)
    subject_matrix = np.zeros((len(data), len(subjects)), order="F")
    subject_matrix[np.arange(len(data)), subject_code] = 1
    design = np.column_stack([np.ones(len(data))] + [
        data.CLASS.eq(group).to_numpy(float) for group in groups[1:]])
    response = data[["cosine", "sine"]].to_numpy()
    householder, tau, _, info = dgeqrf(subject_matrix, overwrite_a=True)
    assert info == 0
    joined = np.asfortranarray(np.column_stack([response, design]))
    _, work, info = dormqr("L", "T", householder, tau, joined, lwork=-1)
    assert info == 0
    transformed, _, info = dormqr("L", "T", householder, tau, joined,
                                  lwork=int(work[0]), overwrite_c=True)
    assert info == 0
    np.testing.assert_allclose(transformed[:, :2].T @ transformed[:, :2],
                               response.T @ response, rtol=1e-11, atol=1e-9)
    strata = []
    for name, part in [("Error: subject", transformed[:len(subjects)]),
                       ("Error: Within", transformed[len(subjects):])]:
        y, x = part[:, :2], part[:, 2:]
        # Same constant-column exclusion threshold used by R's aov().
        included = (x * x).sum(axis=0) > 1e-5
        strata.append((name, y, x[:, included], np.flatnonzero(included)))
    return strata


def class_test(y, x, column_ids):
    """Sequential CLASS SSCP and residual SSCP, then Pillai's trace test."""
    assert np.linalg.matrix_rank(x) == x.shape[1]
    q, _ = qr(x, mode="economic")
    effects = q.T @ y
    class_columns = column_ids > 0
    hypothesis = effects[class_columns].T @ effects[class_columns]
    residuals = y - q @ effects
    error = residuals.T @ residuals
    residual_df = len(y) - x.shape[1]
    class_df = int(class_columns.sum())
    assert np.linalg.matrix_rank(error) == 2 and residual_df > 1
    roots = eigh(hypothesis, hypothesis + error, eigvals_only=True)
    assert roots.min() > -1e-10 and roots.max() < 1 + 1e-10
    pillai = float(np.clip(roots, 0, 1).sum())
    responses = 2
    s = min(responses, class_df)
    numerator_df = s * (abs(responses - class_df) + s)
    denominator_df = s * (residual_df - responses + s)
    statistic = (denominator_df / numerator_df) * pillai / (s - pillai)
    p = float(f.sf(statistic, numerator_df, denominator_df))

    # Independently fit the transformed model with public statsmodels MANOVA.
    # For CLASS, the joint coefficient test equals the sequential term after
    # the intercept, since there are no later fixed-effect terms.
    contrast = np.eye(x.shape[1])[class_columns]
    independent = MANOVA(y, x).mv_test([("CLASS", contrast)]).results["CLASS"]
    np.testing.assert_allclose(hypothesis, independent["H"], rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(error, independent["E"], rtol=1e-9, atol=1e-8)
    expected = independent["stat"].loc["Pillai's trace"]
    np.testing.assert_allclose(
        [pillai, statistic, numerator_df, denominator_df, p],
        expected[["Value", "F Value", "Num DF", "Den DF", "Pr > F"]].to_numpy(float),
        rtol=1e-8, atol=1e-12)
    return dict(term="CLASS", term_df=class_df, residual_df=residual_df,
                pillai_trace=pillai, approximate_F=statistic,
                numerator_df=numerator_df, denominator_df=denominator_df,
                p_value=p, residual_condition_number=float(np.linalg.cond(error)))


def main():
    args = parser('Run the archived Python MANOVA.').parse_args()
    result_path = args.output_dir / 'results/azimuth_manova_author_example.csv'
    if result_path.exists():
        raise FileExistsError(f"Review before replacing {result_path}")
    data, _ = read_visits(args.input_dir)
    rows = []
    for name, response, design, column_ids in error_strata(data):
        row = class_test(response, design, column_ids)
        row.update(error_stratum=name, n_subjects=data.subject.nunique(),
                   n_visits=len(data), n_groups=4,
                   model="cbind(cos(theta_rad), sin(theta_rad)) ~ CLASS + Error(0 + subject)",
                   source_doi="10.1111/2041-210x.70227",
                   software=f"Python; SciPy {scipy.__version__}; statsmodels {statsmodels.__version__}",
                   verification="Orthogonal projection checked; H, E and Pillai independently checked against statsmodels; no R execution",
                   notes="Unbalanced visit counts; retain both error strata; shared visit assignments retained. No new effect size or post-hoc test added.")
        rows.append(row)
    result = pd.DataFrame(rows)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(result_path, index=False, encoding="utf-8-sig", mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(result_path, float_precision="round_trip"), result)
    print(result[["error_stratum", "pillai_trace", "approximate_F", "numerator_df",
                  "denominator_df", "p_value", "residual_df"]].to_string(index=False))
    print("Saved:", result_path)


if __name__ == "__main__":
    main()
