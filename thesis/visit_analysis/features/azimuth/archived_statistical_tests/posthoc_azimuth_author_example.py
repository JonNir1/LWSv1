"""Three focused LWS comparisons using the author-example MANOVA model.

Refit the same model on each pair, test CLASS in the significant Within
stratum, and apply Holm jointly to the three pairwise p-values. This focused
post-hoc family extends the published omnibus model under the project's
existing LWS comparison policy; it is not copied from the authors' example.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .analyze_azimuth_author_example import class_test, error_strata
from ..azimuth_components import read_visits
from .paths import parser



def main():
    args = parser('Run archived MANOVA post-hoc comparisons.').parse_args()
    result_dir = args.output_dir / 'results'
    output = result_dir / 'azimuth_manova_author_example_posthoc.csv'
    omnibus_path = result_dir / 'azimuth_manova_author_example.csv'
    if output.exists():
        raise FileExistsError(f"Review before replacing {output}")
    omnibus = pd.read_csv(omnibus_path, float_precision="round_trip")
    within = omnibus.loc[omnibus.error_stratum.eq("Error: Within")]
    assert len(within) == 1 and within.p_value.iloc[0] < .05
    data, _ = read_visits(args.input_dir)
    rows = []
    for other in ["TR", "DIS", "ID"]:
        pair = data.loc[data.CLASS.isin(["LWS", other])].copy()
        for stratum, y, x, column_ids in error_strata(pair, ["LWS", other]):
            if stratum != "Error: Within":
                continue
            row = class_test(y, x, column_ids)
            row.update(comparison=f"LWS / {other}", error_stratum=stratum,
                       n_subjects=pair.subject.nunique(), n_visits=len(pair), n_groups=2,
                       n_LWS=int(pair.CLASS.eq("LWS").sum()),
                       n_comparison=int(pair.CLASS.eq(other).sum()),
                       correction="Holm", correction_family="Azimuth MANOVA Within: three LWS comparisons",
                       model=omnibus.model.iloc[0], source_doi=omnibus.source_doi.iloc[0],
                       software=omnibus.software.iloc[0],
                       notes="Same visit-level model refitted to each pair; joint cosine/sine test; no directional component claim. Subject-stratum omnibus nonsignificant; no post-hoc family in that stratum. Unequal counts and shared event assignments retained.")
            rows.append(row)
    result = pd.DataFrame(rows)
    raw = result.p_value.to_numpy()
    adjusted = multipletests(raw, method="holm")[1]
    order = np.argsort(raw)
    np.testing.assert_allclose(adjusted[order],
                               np.minimum(1, np.maximum.accumulate(raw[order] * [3, 2, 1])))
    result["p_adjusted"] = adjusted
    result["reject_at_0_05"] = adjusted < .05
    result.to_csv(output, index=False, encoding="utf-8-sig", mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(output, float_precision="round_trip"), result)

    print(result[["comparison", "pillai_trace", "approximate_F", "numerator_df",
                  "denominator_df", "p_value", "p_adjusted", "reject_at_0_05"]].to_string(index=False))
    print("Saved:", output)


if __name__ == "__main__":
    main()
