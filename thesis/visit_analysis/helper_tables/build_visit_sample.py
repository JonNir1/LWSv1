"""Initial visit sample: the ONLY row filter is is_valid_trial == True.

Adapted from sections 1-3 of scripts/build_incoming_saccades_table.py.
One row per original target visit; DIS visits have not been constructed here.
The source snapshot is already processed data, not raw gaze samples.
Old outlier annotations are omitted; no outlier-based filtering is performed.
Run from any directory with the project's Python environment.
"""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.student_loader import load_snapshot


def build_sample():
    data = load_snapshot(ROOT / "data_snapshot")
    visits = data["visits"]
    metadata = data["metadata"]
    movements = data["eye_movements"]
    trial_keys = ["subject", "trial"]
    event_keys = trial_keys + ["eye", "event"]
    visit_keys = trial_keys + ["eye", "target", "visit"]
    assert not metadata.duplicated(trial_keys).any()
    assert not movements.duplicated(event_keys).any()
    assert not visits.duplicated(visit_keys).any()

    # Remove obsolete annotations, not the events that carry those annotations.
    visits = visits.drop(columns=["num_outlier_fixations"], errors="ignore")
    movements = movements.drop(columns=["is_outlier", "outlier_reasons"])
    trial_info = metadata[trial_keys + ["trial_category", "is_valid_trial", "px2deg"]]
    sample = visits.merge(trial_info, on=trial_keys, how="left",
                          validate="many_to_one", indicator=True)
    assert sample["_merge"].eq("both").all(), "Visit missing trial metadata"
    sample = sample.drop(columns="_merge")
    sample = sample.loc[sample["is_valid_trial"].eq(True)].copy()
    expected_count = len(sample)

    # Preserve all original visit classifications, including identification visits.
    # No LWS/TR selection, deduplication of shared fixations, or quality filtering.
    sample["first_fixation_event"] = sample["event"].str[0]

    # Reuse the original chronological predecessor lookup. The predecessor is
    # not necessarily a saccade: incoming_event_type must be checked later.
    ordered = movements.sort_values(event_keys[:3] + ["start_time", "end_time", "event"])
    groups = ordered.groupby(trial_keys + ["eye"], sort=False, observed=True)
    incoming_columns = [column for column in movements if column not in trial_keys + ["eye"]]
    for column in incoming_columns:
        ordered[f"incoming_{column}"] = groups[column].shift(1)

    first_columns = [column for column in movements if column not in trial_keys + ["eye"]]
    lookup = ordered.rename(columns={column: f"first_fixation_{column}"
                                     for column in first_columns})
    sample = sample.merge(lookup, on=trial_keys + ["eye", "first_fixation_event"],
                          how="left", validate="many_to_one")

    assert len(sample) == expected_count
    assert not sample.duplicated(visit_keys).any()
    assert sample["is_valid_trial"].eq(True).all()
    assert not any("outlier" in column for column in sample)
    output = Path(__file__).with_name("visit_sample.csv")
    if output.exists():
        raise FileExistsError(f"Output already exists; review before replacing: {output}")
    sample.to_csv(output, index=False, encoding="utf-8-sig")
    saved = pd.read_csv(output)
    assert len(saved) == expected_count and saved.columns.tolist() == sample.columns.tolist()
    print(f"Original visits: {len(visits)}; valid-trial visits: {len(sample)}")
    print(f"Subjects: {sample.subject.nunique()}; trials with visits: "
          f"{len(sample[trial_keys].drop_duplicates())}")
    print("Original classification flags:", sample[["is_lws", "is_target_return", "is_identification"]].sum().to_dict())
    print("Missing first-event matches:", int(sample.first_fixation_event_type.isna().sum()))
    print(f"Saved and checked: {output}")
    return sample


if __name__ == "__main__":
    sample = build_sample()
