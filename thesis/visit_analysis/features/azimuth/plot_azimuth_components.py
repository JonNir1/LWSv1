"""Render the existing polar A / subject-component B with saved rank tests."""
import pandas as pd

from azimuth_components import draw, parse_paths, read_visits


def main():
    paths = parse_paths()
    results = pd.read_csv(paths.output_dir / "results/azimuth_components_statistics.csv")
    omnibus = results.loc[results.test.eq("Friedman")].set_index("component")
    pairs = results.loc[results.test.eq("Wilcoxon signed-rank")]
    lines = []
    for component in ["cosine", "sine"]:
        row = omnibus.loc[component]
        lines.append(f"{component.capitalize()} Friedman: Q(3) = {row.statistic_value:.3f}; "
                     f"p (Holm, 2 tests) = {row.p_adjusted:.4g}.")
    labels = [f"{row.comparison.replace(' / ', ' vs ')} = {row.p_adjusted:.4g}"
              for row in pairs.itertuples()]
    lines.append("Cosine Wilcoxon, two-sided, p (Holm, 6 planned tests): " + "; ".join(labels) + ".")
    lines.append("Sine: no post-hoc tests. Signed-rank inference assumes symmetric differences; LWS/ID asymmetry noted.")
    data, means = read_visits(paths.input_dir)
    draw(data, means, paths.output_dir / "graphs/azimuth_components_A_B.png", lines)


if __name__ == "__main__":
    main()
