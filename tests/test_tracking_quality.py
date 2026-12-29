import numpy as np
import pandas as pd

from analysis.tracking_quality.raw_samples import load_subject_samples, marker_visible


def _gaze_row(time: int) -> dict:
    row = {
        "RTTime": time, "HardwareTimestamp": time * 1000, "ImageNum": 1, "ConditionName": "color",
    }
    for eye in ("LeftEye", "RightEye"):
        row.update({
            f"GazePointValidity{eye}": 1, f"GazePointPositionDisplayX{eye}": 0.5,
            f"GazePointPositionDisplayY{eye}": 0.5, f"PupilValidity{eye}": 1, f"PupilDiameter{eye}": 3.0,
            f"GazeOriginValidity{eye}": 1,
        })
        row.update({f"GazeOriginPositionUser{a}{eye}": 650.0 for a in "XYZ"})
        row.update({f"GazeOriginPositionTrackBox{a}{eye}": 0.5 for a in "XYZ"})
    return row


def test_loader_numbers_trials_and_zeroes_time(tmp_path):
    gaze_path, triggers_path = tmp_path / "gaze.txt", tmp_path / "triggers.txt"
    pd.DataFrame([_gaze_row(t) for t in range(100, 130, 2)]).to_csv(gaze_path, sep="\t", index=False)
    pd.DataFrame(
        {"ClockTime": [99, 104, 110, 116, 120], "BioSemiCode": [101, 15, 16, 15, 16]}
    ).to_csv(triggers_path, sep="\t", index=False)

    samples = load_subject_samples(str(gaze_path), str(triggers_path))

    assert samples.groupby("trial")["t"].apply(list).to_dict() == {1: [0, 2, 4, 6], 2: [0, 2, 4]}
    assert set(samples["block"]) == {1}
    assert samples["left_distance_cm"].iloc[0] == 65.0
    assert samples["left_trackbox_offset"].iloc[0] == 0.0


def test_marker_visible_from_mark_until_confirm_or_reject():
    codes = [np.nan, 211, np.nan, 221, np.nan, 212, 211, 231, np.nan, 211, np.nan]
    expected = [0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1]
    assert marker_visible(range(len(codes)), codes).astype(int).tolist() == expected
