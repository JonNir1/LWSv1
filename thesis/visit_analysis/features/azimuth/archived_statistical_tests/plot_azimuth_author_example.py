"""Prepare the author-example MANOVA input and create polar A / descriptive B.

Run normally to create the descriptive figure. With --rscript PATH, first run
the accompanying base-R script using the original author error specification.
All existing source tables and previous analyses are preserved.
"""
from pathlib import Path
import subprocess
import tempfile

import pandas as pd

from ..azimuth_components import draw, read_visits
from .paths import parser


def main():
    cli = parser('Plot the archived MANOVA comparison.')
    cli.add_argument("--rscript", type=Path)
    args = cli.parse_args()
    data, summaries = read_visits(args.input_dir)
    result_path = args.output_dir / 'results/azimuth_manova_author_example.csv'
    figure_path = args.output_dir / 'graphs/azimuth_author_example_A_B.png'
    if figure_path.exists():
        raise FileExistsError(figure_path)
    if args.rscript:
        if result_path.exists():
            raise FileExistsError(result_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="lws_azimuth_") as temporary:
            source = Path(temporary) / "visits.csv"
            data[["subject", "CLASS", "theta_rad"]].to_csv(source, index=False)
            subprocess.run([str(args.rscript), str(Path(__file__).with_name("analyze_azimuth_author_example.R")),
                            str(source), str(result_path)], check=True)
    lines = []
    if result_path.exists():
        result = pd.read_csv(result_path)
        for row in result.loc[result.term.eq("CLASS")].itertuples():
            lines.append(f"Author-example MANOVA, {row.error_stratum}: Pillai = {row.pillai_trace:.5g}; "
                         f"F({row.numerator_df:g}, {row.denominator_df:g}) = {row.approximate_F:.4g}; "
                         f"p = {row.p_value:.4g}.")
        lines.append("All CLASS error strata shown. Unbalanced visit counts require interpretation of the complete model output.")
    else:
        lines.append("Author-example MANOVA has not yet been run; panels show descriptive data only.")
    draw(data, summaries, figure_path, lines)


if __name__ == "__main__":
    main()
