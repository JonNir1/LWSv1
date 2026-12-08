"""Participant mean cosine/sine: Friedman, gated Wilcoxon and joint Holm.

Agreed 2026-12-08: Holm over two Friedman tests. For a component passing
that gate, test LWS vs TR/DIS/ID. The planned post-hoc family has six tests;
untested component comparisons receive p=1 only for the Holm calculation.
Save the component test results separately from the archived analyses.
"""
import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, rankdata, skew, wilcoxon
from statsmodels.stats.multitest import multipletests

from azimuth_components import GROUPS, parse_paths, read_visits

FEATURE = "Azimuth (participant sine/cosine Friedman; joint Holm)"


def signed_rank(values):
    """Exact conditional two-sided test, retaining ties and omitting zeros."""
    nonzero = values[values != 0]
    ranks = rankdata(abs(nonzero), method="average")
    statistic = min(ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum())
    integer_ranks = np.rint(2 * ranks).astype(int)
    ways = np.zeros(integer_ranks.sum() + 1, dtype=np.int64)
    ways[0] = 1
    for rank in integer_ranks:
        ways[rank:] += ways[:-rank].copy()
    assert ways.sum() == 2 ** len(nonzero)
    p = min(1., 2 * ways[:int(round(2 * statistic)) + 1].sum() / 2 ** len(nonzero))
    if len(nonzero) == len(values) and len(np.unique(abs(nonzero))) == len(nonzero):
        np.testing.assert_allclose(p, wilcoxon(values, alternative="two-sided", method="exact").pvalue)
    return float(statistic), float(p)


def main():
    paths = parse_paths()
    output = paths.output_dir / 'results/azimuth_components_statistics.csv'
    subjects = paths.output_dir / 'results/azimuth_components_subject_means.csv'
    if output.exists() or subjects.exists():
        raise FileExistsError("Review existing component analysis before replacing")
    data, means = read_visits(paths.input_dir)
    counts = data.groupby(["subject", "CLASS"]).size().unstack().reindex(columns=GROUPS)
    subject_table = pd.DataFrame(index=counts.index)
    rows = []
    pivots = {}
    common = dict(feature=FEATURE, n_subjects=len(counts),
                  analysis_variant="participant_components_joint_holm_main_with_identification",
                  input_table="results/azimuth_components_subject_means.csv",
                  software=f"SciPy {scipy.__version__}; statsmodels Holm",
                  n_DIS=int(counts.DIS.sum()), n_LWS=int(counts.LWS.sum()),
                  n_TR=int(counts.TR.sum()), n_ID=int(counts.ID.sum()),
                  notes="Equal participant weight; subject means of visit cosine/sine; no amplitude weighting. Holm across two omnibus tests and a planned six-test post-hoc family. No correction across other features; component tests depend on screen axes and can miss joint/shape differences.")
    for component in ["cosine", "sine"]:
        values = means[component].unstack().reindex(index=counts.index, columns=GROUPS)
        assert values.notna().all().all() and values.abs().le(1).all().all()
        pivots[component] = values
        ranks = values.rank(axis=1, method="average")
        for group in GROUPS:
            subject_table[f"{group}_{component}_mean"] = values[group]
            subject_table[f"{group}_{component}_rank"] = ranks[group]
            subject_table[f"{group}_n_visits"] = counts[group]
        result = friedmanchisquare(*(values[group] for group in GROUPS))
        n, k = values.shape
        ties = sum(sum(c ** 3 - c for c in np.unique(row, return_counts=True)[1])
                   for row in values.to_numpy())
        q = (12 / (n * k * (k + 1)) * (ranks.sum().to_numpy() ** 2).sum()
             - 3 * n * (k + 1)) / (1 - ties / (n * (k ** 3 - k)))
        np.testing.assert_allclose(result.statistic, q)
        rows.append(dict(common, component=component, test="Friedman",
                         summary_measure=f"Participant mean {component}",
                         comparison="DIS / LWS / TR / ID", n_groups=4,
                         statistic_name="Q", statistic_value=float(result.statistic), df=3,
                         p_value=float(result.pvalue), p_method="Asymptotic chi-square",
                         correction="Holm", correction_family="Azimuth: two component omnibus tests",
                         correction_family_size=2, status="Exploratory"))
    omnibus_adjusted = multipletests([r["p_value"] for r in rows], method="holm")[1]
    for row, p in zip(rows, omnibus_adjusted):
        row.update(p_adjusted=float(p), reject_at_0_05=bool(p < .05))

    planned_p = np.ones(6)
    pair_rows = []
    for index, component in enumerate(["cosine", "sine"]):
        if not rows[index]["reject_at_0_05"]:
            continue
        for j, other in enumerate(["TR", "DIS", "ID"]):
            differences = (pivots[component].LWS - pivots[component][other]).to_numpy()
            statistic, p = signed_rank(differences)
            planned_p[3 * index + j] = p
            pair_rows.append(dict(common, component=component, test="Wilcoxon signed-rank",
                                  summary_measure=f"Participant mean {component}",
                                  comparison=f"LWS / {other}", n_groups=2,
                                  statistic_name="W", statistic_value=statistic,
                                  p_value=p, alternative="two-sided",
                                  p_method="Exact conditional two-sided sign enumeration; average tied ranks; zeros omitted",
                                  median_difference_component=float(np.median(differences)),
                                  difference_units="unitless component value",
                                  difference_direction=f"LWS minus {other}",
                                  n_positive=int((differences > 0).sum()),
                                  n_negative=int((differences < 0).sum()),
                                  n_zero=int((differences == 0).sum()),
                                  difference_skewness=float(skew(differences, bias=False)),
                                  correction="Holm", correction_family="Azimuth: six planned LWS component comparisons",
                                  correction_family_size=6,
                                  planned_index=3 * index + j,
                                  status="Conditional on signed-rank symmetry"))
    adjusted = multipletests(planned_p, method="holm")[1]
    order = np.argsort(planned_p)
    np.testing.assert_allclose(adjusted[order], np.minimum(
        1, np.maximum.accumulate(planned_p[order] * np.arange(6, 0, -1))))
    for row in pair_rows:
        p = adjusted[row.pop("planned_index")]
        row.update(p_adjusted=float(p), reject_at_0_05=bool(p < .05))
    results = pd.DataFrame(rows + pair_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    subject_table.to_csv(subjects, encoding="utf-8-sig", mode="x")
    results.to_csv(output, index=False, encoding="utf-8-sig", mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(output, float_precision="round_trip"), results)
    print(results[["component", "test", "comparison", "statistic_value", "p_value",
                   "p_adjusted", "reject_at_0_05"]].to_string(index=False))
    print("Paired difference diagnostics:")
    print(results.loc[results.test.eq("Wilcoxon signed-rank"),
                      ["component", "comparison", "median_difference_component", "n_positive",
                       "n_negative", "n_zero", "difference_skewness"]].to_string(index=False))
    print("Saved:", output)


if __name__ == "__main__":
    main()
