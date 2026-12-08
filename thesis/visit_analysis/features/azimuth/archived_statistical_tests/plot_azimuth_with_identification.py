"""Circular azimuth summaries and paired mean-vector permutation tests.

Run: .venv/Scripts/python.exe visit_analysis/graphs/codes/plot_azimuth.py
Adapted from statistics/azimuth/circular_azimuth.py for current visit samples.
All visit assignments retained, including shared incoming events.
Reuses existing matching; never changes source data or older azimuth outputs.
Estimand: differences in equal-subject mean resultant vectors, not pure mean
direction or full angular distributions. Opposite peaks can cancel; small R
does not imply a uniform distribution. No tan transformation or median degrees.
Permutation calibration assumes exchangeable condition labels within subjects;
unequal observation counts and observational groups make this exploratory.
Sources: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.circmean.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
"""
from itertools import permutations, product
from pathlib import Path

from .paths import parser
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.stats import circmean, circstd, permutation_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = ["DIS", "LWS", "TR", "ID"]
COLORS = ["#35964f", "#2866b8", "#ec851b", "#9654a3"]
N_PERM = 99_999
SEED = 20260929
TEST_NAME = "Within-subject mean-vector permutation"


def vector_statistic(*samples, axis=-1):
    """Sum squared distances between condition means (complex = C + i*S)."""
    means = [np.mean(sample, axis=axis) for sample in samples]
    return sum(abs(means[i] - means[j]) ** 2
               for i in range(len(means)) for j in range(i + 1, len(means)))


def check_method():
    """Verify wrap-around and paired permutations against exhaustive enumeration."""
    z = np.exp(1j * np.deg2rad([359, 1])).mean()
    assert abs(np.angle(z, deg=True)) < 1e-10
    assert abs(np.exp(1j * np.deg2rad([0, 180])).mean()) < 1e-12
    toy = np.array([[.1+.2j, .4-.3j, -.5+.1j, .2+.5j], [.6+.1j, -.2+.2j, .1-.4j, -.3+.4j]])
    for k in [2, 3, 4]:
        samples = [toy[:, g] for g in range(k)]
        exact = permutation_test(samples, vector_statistic, permutation_type="samples",
                                 alternative="greater", vectorized=True, n_resamples=np.inf)
        manual = []
        orders = list(permutations(range(k)))
        for choices in product(orders, repeat=len(toy)):
            shuffled = np.array([toy[s, list(order)] for s, order in enumerate(choices)])
            manual.append(vector_statistic(*shuffled.T))
        np.testing.assert_allclose(np.sort(exact.null_distribution), np.sort(manual))
        assert np.isclose(exact.pvalue, np.mean(np.array(manual) >= exact.statistic - 1e-14))
        # Changing the angular origin cannot change vector distances.
        assert np.isclose(vector_statistic(*samples),
                          vector_statistic(*[v * np.exp(.7j) for v in samples]))


def describe_vector(c, s):
    r = np.clip(np.hypot(c, s), 0, 1)
    direction = np.degrees(np.arctan2(s, c)) % 360 if r > 1e-12 else np.nan
    sd = np.degrees(np.sqrt(-2 * np.log(r))) if r > 0 else np.inf
    return direction, r, sd


def save_table_once(table, path):
    """Reuse an identical table; do not silently replace changed analyses."""
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
    else:
        table.to_csv(path, index=False, lineterminator="\n")
    pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)


def run_analysis(incoming_table, project_dir, sensitivity=False):
    check_method()
    root = Path(project_dir)
    output = root / "results"
    stem = "azimuth_with_identification"
    feature = "Azimuth (with identification)"
    graphs = root / "graphs" / "with_identification"
    graphs.mkdir(parents=True,exist_ok=True)
    if (graphs/(stem+".png")).exists():
        raise FileExistsError(graphs/(stem+".png"))
    data = incoming_table.copy()
    data["group"] = data["visit_category"].replace({"Distractor": "DIS"})
    valid = data.dropna(subset=["incoming_azimuth"]).copy()
    assert set(valid["group"]) == set(GROUPS)
    assert np.isfinite(valid["incoming_azimuth"]).all()
    assert valid["incoming_azimuth"].between(0, 360).all()
    theta = np.deg2rad(valid["incoming_azimuth"].to_numpy())
    valid["cosine"] = np.cos(theta)
    valid["sine"] = np.sin(theta)
    np.testing.assert_allclose(valid["cosine"] ** 2 + valid["sine"] ** 2, 1)
    records = []
    for (subject, group), part in valid.groupby(["subject", "group"], sort=True):
        c, s = part[["cosine", "sine"]].mean()
        direction, r, sd = describe_vector(c, s)
        radians = np.deg2rad(part["incoming_azimuth"])
        assert abs((direction - np.degrees(circmean(radians)) + 180) % 360 - 180) < 1e-8
        assert np.isclose(sd, np.degrees(circstd(radians)))
        records.append(dict(subject=subject, group=group, n_valid=len(part),
                            mean_cos=c, mean_sin=s, circular_mean_deg=direction,
                            resultant_length=r, circular_sd_deg=sd))
    subjects = pd.DataFrame(records)
    pivot_c = subjects.pivot(index="subject", columns="group", values="mean_cos")[GROUPS]
    pivot_s = subjects.pivot(index="subject", columns="group", values="mean_sin")[GROUPS]
    assert len(pivot_c) == data["subject"].nunique()
    assert pivot_c.notna().all().all() and pivot_s.notna().all().all()
    vectors = pivot_c.to_numpy() + 1j * pivot_s.to_numpy()
    descriptions = []
    for group in GROUPS:
        for weighting, part in [("equal_subjects", subjects[subjects.group == group]),
                                ("pooled_observations", valid[valid.group == group])]:
            cols = ["mean_cos", "mean_sin"] if weighting == "equal_subjects" else ["cosine", "sine"]
            c, s = part[cols].mean()
            direction, r, sd = describe_vector(c, s)
            descriptions.append(dict(group=group, weighting=weighting,
                                     n_subjects=len(pivot_c), n_valid=int((valid.group == group).sum()),
                                     mean_cos=c, mean_sin=s, circular_mean_deg=direction,
                                     resultant_length=r, circular_sd_deg=sd))
    group_table = pd.DataFrame(descriptions)
    save_table_once(subjects, output / (stem + "_subject_vectors.csv"))
    save_table_once(group_table, output / (stem + "_group_vectors.csv"))
    print("Valid counts:", valid.groupby("group").size().to_dict())
    print("Missing angles:", data.groupby("group").incoming_azimuth.apply(lambda v: v.isna().sum()).to_dict())
    print("Stored angles: degrees, 0/360=right, 90=up, 180=left, 270=down.")
    print("C=mean(cos(theta)); S=mean(sin(theta)); R=hypot(C,S); angle=atan2(S,C).")
    print("H0 for permutation calibration: condition labels of subject mean vectors are exchangeable within subject.")
    print("Omnibus T=sum over group pairs |mean_subject_vector(g)-mean_subject_vector(h)|^2.")
    print("Pairwise T=|mean_subject_vector(LWS)-mean_subject_vector(other)|^2; nondirectional distance.")
    print("Unequal observation counts and observational conditions limit exchangeability; exploratory inference.")
    print(group_table.to_string(index=False))
    rows = []

    def test(indices, comparison, seed):
        result = permutation_test([vectors[:, i] for i in indices], vector_statistic,
                                  permutation_type="samples", vectorized=True,
                                  alternative="greater", n_resamples=N_PERM, batch=1000,
                                  rng=np.random.default_rng(seed))
        # SciPy may retain complex dtype from the input, even for real distances.
        # Check explicitly before converting; both vector components were tested.
        assert np.all(np.imag(result.null_distribution) == 0)
        assert np.imag(result.statistic) == 0 and np.imag(result.pvalue) == 0
        observed = float(np.real(result.statistic))
        p_value = float(np.real(result.pvalue))
        null_distribution = np.real(result.null_distribution)
        means = vectors[:, indices].mean(axis=0)
        manual = sum(abs(means[i] - means[j]) ** 2 for i in range(len(indices))
                     for j in range(i + 1, len(indices)))
        assert np.isclose(observed, manual)
        tolerance = abs(observed) * 100 * np.finfo(float).eps
        exceedances = int(np.sum(null_distribution >= observed - tolerance))
        assert np.isclose(p_value, (1 + exceedances) / (1 + N_PERM))
        row = dict(feature=feature, test=TEST_NAME, comparison=comparison,
                   summary_measure="Subject mean (cos(theta), sin(theta)); equal subject weights",
                   n_subjects=len(vectors), n_groups=len(indices), statistic_name="T",
                   statistic_value=observed, p_value=p_value,
                   p_method="Monte Carlo within-subject label permutations; plus-one p; upper tail of squared distance",
                   status="Exploratory; conditional on within-subject exchangeability",
                   notes="Mean vector, not pure direction or full distribution; unequal observation counts; shared incoming events retained per visit; DIS-specific trimming; no correction across features; not classification",
                   input_table="results/" + stem + "_subject_vectors.csv",
                   analysis_variant="main_with_identification",
                   n_ID=int((valid.group=="ID").sum()), id_input_table="identification_visits_main.csv",
                   target_input_table="visit_sample_main_duration_count_amplitude_filtered.csv",
                   dis_input_table="dis_visit_sample_sensitivity_no_target_overlap.csv" if sensitivity else "dis_visit_sample_main_filtered.csv",
                   n_DIS=int((valid.group=="DIS").sum()), n_LWS=int((valid.group=="LWS").sum()), n_TR=int((valid.group=="TR").sum()), software=f"SciPy {scipy.__version__}",
                   n_permutations=N_PERM, random_seed=seed, permutation_exceedances=exceedances,
                   p_monte_carlo_se=float(np.sqrt(p_value * (1 - p_value) / (N_PERM + 1))))
        if len(indices) == 2:
            diff = means[0] - means[1]
            row.update(mean_cos_difference=diff.real, mean_sin_difference=diff.imag,
                       mean_vector_distance=abs(diff),
                       angular_difference_deg=float(np.angle(means[0] * means[1].conjugate(), deg=True)))
        rows.append(row)
        return p_value

    p = test([0, 1, 2, 3], "DIS / LWS / TR / ID", SEED)
    if p < .05:
        pair_p = np.array([test([1, 2], "LWS vs TR", SEED + 1),
                           test([1, 0], "LWS vs DIS", SEED + 2),
                           test([1, 3], "LWS vs ID", SEED + 3)])
        order = np.argsort(pair_p)
        adjusted = np.empty(3)
        adjusted[order] = np.minimum(1, np.maximum.accumulate(pair_p[order] * [3, 2, 1]))
        for row, adj in zip(rows[1:], adjusted):
            row.update(correction="Holm", correction_family="Azimuth with identification: three LWS comparisons",
                       p_adjusted=float(adj), reject_at_0_05=bool(adj < .05))
    else:
        print("Omnibus not significant: no post-hoc tests under the agreed analysis policy.")
    save_table_once(pd.DataFrame(rows), output / (stem + '_permutation_statistics.csv'))
    print(pd.DataFrame(rows).to_string(index=False))
    make_figures(valid, vectors, rows, graphs, stem, sensitivity)


def panel_a(ax, valid):
    grid = np.linspace(0, 360, 721)
    for group, color in zip(GROUPS, COLORS):
        angles = valid.loc[valid.group == group, "incoming_azimuth"].to_numpy()
        density = np.empty(len(grid))
        for start in range(0, len(grid), 25):
            delta = (grid[start:start+25, None] - angles + 180) % 360 - 180
            density[start:start+25] = np.exp(-.5 * (delta / 10) ** 2).mean(axis=1) / (10 * np.sqrt(2*np.pi))
        assert np.isclose(np.trapezoid(density, grid), 1, atol=1e-5)
        assert np.isclose(density[0], density[-1])
        ax.plot(grid, density, color=color, lw=2.5, label=f"{group} (n={len(angles):,})")
    ax.set(title="A. Overall group comparison â€” incoming saccade azimuth",
           xlabel="Azimuth (degrees): 0/360 right; 90 up; 180 left; 270 down",
           ylabel="Circular density (per degree)", xlim=(0, 360))
    ax.set_xticks(np.arange(0, 361, 45))
    ax.legend(frameon=False)
    ax.grid(alpha=.2)


def panel_b(axes, vectors):
    for ax, values, label in zip(axes, [vectors.real, vectors.imag],
                               ["Mean cosine (C): left (-) / right (+)", "Mean sine (S): down (-) / up (+)"]):
        for row in values:
            ax.plot(range(4), row, color=".78", lw=1, zorder=1)
        for i, color in enumerate(COLORS):
            ax.scatter(np.full(len(values), i), values[:, i], color=color, s=22, zorder=3)
        ax.plot(range(4), values.mean(axis=0), "ko-", lw=3, label="Mean across subjects", zorder=4)
        ax.axhline(0, color=".5", lw=.8, ls=":")
        ax.set_xticks(range(4), GROUPS)
        ax.set(xlim=(-.2, 3.2), ylim=(-1, 1), ylabel=label)
        ax.grid(alpha=.15)
    axes[0].set_title("B. Within-subject comparison\nof mean azimuth vectors")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")


def make_figures(valid, vectors, rows, graphs, stem, sensitivity):
    plt.rcParams.update({"font.size":13, "axes.titlesize":15})
    fig=plt.figure(figsize=(19,10))
    gs=fig.add_gridspec(2,2,width_ratios=[1.5,1],hspace=.35,wspace=.28,
                        left=.07,right=.98,bottom=.29,top=.88)
    a=fig.add_subplot(gs[:,0])
    panel_a(a,valid)
    a.set_title("A. Overall group comparison\nIncoming saccade azimuth (bandwidth 10°)")
    axes=[fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,1])]
    panel_b(axes,vectors)
    axes[0].legend(frameon=False,fontsize=10,loc="lower left")
    if sensitivity:
        handles,labels=a.get_legend_handles_labels()
        labels=[label.replace("DIS (", "DIS, no target overlap (") for label in labels]
        a.legend(handles,labels,frameon=False,fontsize=11)
    for ax in [a]+axes:
        ax.spines[["top","right"]].set_visible(False)
    status=lambda p:"significant" if p<.05 else "not significant"
    footer=[f"Mean-vector permutation test: T = {rows[0]['statistic_value']:.5f}; p = {rows[0]['p_value']:.4g} ({status(rows[0]['p_value'])}).",
            f"{len(vectors)} subjects; {N_PERM:,} within-subject permutations; cosine and sine tested jointly."]
    for row in rows[1:]:
        footer.append(f"{row['comparison']}: p (Holm) = {row['p_adjusted']:.4g} ({status(row['p_adjusted'])}).")
    if len(rows)==1:
        footer.append("No post-hoc comparisons performed.")
    footer.append("Exploratory: exchangeability assumed; mean vectors, not full angular distributions. No correction across features.")
    fig.text(.5,.05,"\n".join(footer),ha="center",va="bottom",fontsize=14,linespacing=1.5)
    with (graphs/(stem+".png")).open("wb") as handle:
        fig.savefig(handle,format="png",dpi=180)
    plt.close(fig)


def main(input_dir, output_dir, sensitivity=False):
    assert not sensitivity
    root = input_dir
    targets=pd.read_csv(root/"visit_sample_main_duration_count_amplitude_filtered.csv",float_precision="round_trip")
    dis=pd.read_csv(root/("dis_visit_sample_sensitivity_no_target_overlap.csv" if sensitivity else "dis_visit_sample_main_filtered.csv"),float_precision="round_trip")
    assert not targets.duplicated(["subject","trial","eye","target","visit"]).any()
    assert not dis.duplicated(["subject","trial","eye","object","visit"]).any()
    assert not (targets.is_lws & targets.is_target_return).any()
    if sensitivity:
        assert not dis.overlaps_target_visit.any()
    identification=pd.read_csv(root/"identification_visits_main.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(identification,targets.loc[targets.is_identification].reset_index(drop=True))
    columns=["subject","incoming_azimuth"]
    data=pd.concat([dis[columns].assign(visit_category="DIS"),
                    targets.loc[targets.is_lws,columns].assign(visit_category="LWS"),
                    targets.loc[targets.is_target_return,columns].assign(visit_category="TR"),
                    identification[columns].assign(visit_category="ID")],ignore_index=True)
    assert data.incoming_azimuth.notna().all()
    run_analysis(data, output_dir, sensitivity)


if __name__ == "__main__":
    args = parser("Run the archived four-group azimuth permutation tests.").parse_args()
    main(args.input_dir, args.output_dir)
