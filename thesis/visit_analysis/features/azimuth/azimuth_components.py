"""Shared input and A/B figure for the azimuth analyses."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

FEATURE_DIR = Path(__file__).resolve().parent
GROUPS = ["DIS", "LWS", "TR", "ID"]
COLORS = {"DIS": "#35964f", "LWS": "#2866b8", "TR": "#ec851b", "ID": "#9654a3"}


def parse_paths():
    parser = argparse.ArgumentParser(description="Run the azimuth component analysis.")
    parser.add_argument("--input-dir", type=Path, default=FEATURE_DIR.parents[1])
    parser.add_argument("--output-dir", type=Path, default=FEATURE_DIR)
    return parser.parse_args()


def read_visits(input_dir):
    keys = ["subject", "trial", "eye", "visit"]
    fields = keys + ["first_fixation_event", "incoming_azimuth"]
    targets = pd.read_csv(input_dir / "visit_sample_main_duration_count_amplitude_filtered.csv",
                          float_precision="round_trip")
    dis = pd.read_csv(input_dir / "dis_visit_sample_main_filtered.csv",
                     float_precision="round_trip", usecols=fields + ["object"])
    identification = pd.read_csv(input_dir / "identification_visits_main.csv",
                                 float_precision="round_trip")
    pd.testing.assert_frame_equal(identification,
                                 targets.loc[targets.is_identification].reset_index(drop=True))
    assert not targets.duplicated(keys + ["target"]).any()
    assert not dis.duplicated(keys + ["object"]).any()
    assert targets[["is_lws", "is_target_return", "is_identification"]].sum(axis=1).le(1).all()
    frames = [dis[fields].assign(CLASS="DIS")]
    for group, flag in [("LWS", "is_lws"), ("TR", "is_target_return"), ("ID", "is_identification")]:
        frames.append(targets.loc[targets[flag], fields].assign(CLASS=group))
    data = pd.concat(frames, ignore_index=True)
    assert np.isfinite(data.incoming_azimuth).all()
    assert data.incoming_azimuth.between(0, 360).all()
    data["theta_rad"] = np.deg2rad(data.incoming_azimuth)
    data["cosine"] = np.cos(data.theta_rad)
    data["sine"] = np.sin(data.theta_rad)
    summaries = data.groupby(["subject", "CLASS"])[["cosine", "sine"]].mean()
    counts = data.groupby(["subject", "CLASS"]).size().unstack().reindex(columns=GROUPS)
    assert counts.gt(0).all().all() and len(counts) == 28
    print("Visit counts:", data.CLASS.value_counts().to_dict())
    return data, summaries


def draw(data, summaries, figure_path, statistic_lines):
    if figure_path.exists():
        raise FileExistsError(f"Review before replacing {figure_path}")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13})
    fig = plt.figure(figsize=(17, 11))
    layout = fig.add_gridspec(2, 2, width_ratios=[1, 1], wspace=.3, hspace=.45)
    left = layout[:, 0].subgridspec(2, 2, wspace=.42, hspace=.5)
    right = layout[:, 1].subgridspec(2, 1, hspace=.4)
    edges = np.linspace(0, 360, 17)
    percentages = {}
    for group in GROUPS:
        values = data.loc[data.CLASS.eq(group), "incoming_azimuth"].to_numpy() % 360
        counts, _ = np.histogram(values, bins=edges)
        percentages[group] = 100 * counts / len(values)
        np.testing.assert_allclose(percentages[group].sum(), 100)
    radial_max = 5 * np.ceil(max(v.max() for v in percentages.values()) / 5)
    for i, group in enumerate(GROUPS):
        ax = fig.add_subplot(left[i // 2, i % 2], projection="polar")
        ax.bar(np.deg2rad((edges[:-1] + edges[1:]) / 2), percentages[group],
               width=np.deg2rad(22.5), color=COLORS[group], alpha=.65,
               edgecolor="white", linewidth=.6)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_thetagrids(np.arange(0, 360, 45))
        ax.set_ylim(0, radial_max)
        ax.set_yticks(np.arange(5, radial_max + 1, 5))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_rlabel_position(22.5)
        ax.tick_params(labelsize=9)
        ax.set_title(f"{group} (n = {int(data.CLASS.eq(group).sum()):,})", pad=20)
        ax.grid(alpha=.4)
    for i, (component, label) in enumerate([
        ("cosine", "Mean cosine: left (−) / right (+)"),
        ("sine", "Mean sine: down (−) / up (+)"),
    ]):
        ax = fig.add_subplot(right[i, 0])
        values = summaries[component].unstack().reindex(columns=GROUPS)
        for row in values.to_numpy():
            ax.plot(range(4), row, color=".8", lw=1, zorder=1)
        for j, group in enumerate(GROUPS):
            ax.scatter(np.full(len(values), j), values[group], color=COLORS[group], s=24, zorder=3)
        ax.plot(range(4), values.mean(), "ko-", lw=2.5, label="Mean across subjects", zorder=4)
        ax.axhline(0, color=".5", ls=":", lw=.8)
        ax.set(xticks=range(4), xticklabels=GROUPS, xlim=(-.25, 3.25),
               ylim=(-1, 1), ylabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
        if i == 0:
            ax.legend(frameon=False, loc="lower left")
    fig.text(.27, .965, "A. Pooled incoming-saccade azimuth", ha="center", fontsize=15)
    fig.text(.76, .965, "B. Participant mean cosine and sine", ha="center", fontsize=15)
    footer = ["A: 22.5° bins; each class normalized to 100%; common radial scale.",
              "0°/360° right; 90° up; 180° left; 270° down. B: 28 subjects; black line = mean across subjects."]
    footer.extend(statistic_lines)
    fig.text(.5, .025, "\n".join(footer), ha="center", va="bottom", fontsize=11, linespacing=1.5)
    fig.subplots_adjust(left=.055, right=.98, bottom=.23, top=.88)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=200, facecolor="white")
    plt.close(fig)
    print("Saved:", figure_path)
