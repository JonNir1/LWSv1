"""Build the per-visit minimum and RMS fixation distances from object center."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


VISIT_DIR = Path(__file__).resolve().parents[1]
TRIAL_KEYS = ["subject", "trial"]
EVENT_KEYS = TRIAL_KEYS + ["eye", "event"]
OBJECT_KEYS = TRIAL_KEYS + ["object"]
VISIT_KEYS = OBJECT_KEYS + ["eye", "visit"]


def summarize_visits(visits, members, source):
    """Aggregate distances for the retained member fixations of each visit."""
    assert not members.duplicated(VISIT_KEYS + ["event"]).any()
    assert np.isfinite(members.distance_DVA).all()
    assert members.distance_DVA.between(0, 1.75).all()

    members["distance_squared"] = members.distance_DVA ** 2
    distances = members.groupby(VISIT_KEYS, as_index=False).agg(
        minimum_error_DVA=("distance_DVA", "min"),
        n_fixations=("event", "size"),
        mean_squared_distance=("distance_squared", "mean"),
    )
    distances["fixation_spread_DVA"] = np.sqrt(distances.pop("mean_squared_distance"))
    result = visits.merge(distances, on=VISIT_KEYS, validate="one_to_one")
    assert len(result) == len(visits)
    assert result.n_fixations.eq(result.num_fixations).all()
    result["source"] = source
    columns = ["subject", "trial", "eye", "object", "visit", "group",
               "first_fixation_event", "minimum_error_DVA", "n_fixations",
               "fixation_spread_DVA", "included_in_sensitivity", "source"]
    return result[columns]


def main(input_dir, snapshot_dir, dis_members_path, output):
    if output.exists():
        raise FileExistsError(output)

    targets = pd.read_csv(
        input_dir / "visit_sample_main_duration_count_amplitude_filtered.csv",
        float_precision="round_trip",
    )
    targets = targets.loc[targets.is_lws | targets.is_target_return].copy()
    targets = targets.rename(columns={"target": "object"})
    targets["group"] = np.where(targets.is_lws, "LWS", "TR")
    targets["included_in_sensitivity"] = True

    originals = pd.read_pickle(snapshot_dir / "visits.pkl").rename(columns={"target": "object"})
    events = pd.read_pickle(snapshot_dir / "eye_movements.pkl")
    centers = pd.read_pickle(snapshot_dir / "icons.pkl").rename(
        columns={"icon": "object", "x": "object_x", "y": "object_y"}
    )
    members = targets[VISIT_KEYS + ["px2deg"]].merge(
        originals[VISIT_KEYS + ["event"]], on=VISIT_KEYS, validate="one_to_one"
    ).explode("event")
    members = members.merge(
        events[EVENT_KEYS + ["event_type", "x", "y"]], on=EVENT_KEYS,
        how="left", validate="many_to_one",
    )
    members = members.merge(
        centers[OBJECT_KEYS + ["object_x", "object_y"]], on=OBJECT_KEYS,
        how="left", validate="many_to_one",
    )
    assert members.event_type.eq("FIXATION").all()
    members["distance_DVA"] = np.hypot(
        members.x - members.object_x, members.y - members.object_y
    ) * members.px2deg

    dis = pd.read_csv(input_dir / "dis_visit_sample_main_filtered.csv",
                      float_precision="round_trip")
    dis["group"] = "DIS"
    dis["included_in_sensitivity"] = ~dis.overlaps_target_visit
    dis_members = pd.read_csv(dis_members_path, usecols=VISIT_KEYS + ["event", "distance_DVA"],
                              float_precision="round_trip")
    dis_members = dis_members.merge(dis[VISIT_KEYS], on=VISIT_KEYS, validate="many_to_one")

    data = pd.concat([summarize_visits(targets, members, "target_MAIN"),
                      summarize_visits(dis, dis_members, "DIS_MAIN")], ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        data.to_csv(handle, index=False)
    print(data.groupby("group").size().to_string())
    print("Saved:", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=VISIT_DIR)
    parser.add_argument("--snapshot-dir", type=Path, default=VISIT_DIR.parent / "data_snapshot")
    parser.add_argument("--dis-members-path", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=VISIT_DIR / "results/visit_object_distance_features.csv")
    main(**vars(parser.parse_args()))
