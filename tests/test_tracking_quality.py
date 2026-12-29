import numpy as np
import pandas as pd
import pytest

from analysis.tracking_quality import accuracy, metrics
from analysis.tracking_quality.build import window_masks
from analysis.tracking_quality.raw_samples import load_subject_samples, marker_visible


def test_loss_percentages_split_blinks_from_other_loss():
    valid = np.array([True, False, False, True, False, True, True, True, True, True])
    blink = np.array([False, True, True, False, False, False, False, False, False, False])
    assert metrics.loss_percentages(valid, blink) == pytest.approx((30.0, 20.0, 10.0))


def test_blink_duration_limits():
    for gap, is_blink in [(4, False), (5, True), (50, True), (51, False)]:
        valid = np.r_[True, np.zeros(gap, bool), True]
        assert metrics.blink_mask(valid, valid, sample_ms=10).any() == is_blink


def test_precision_of_a_known_signal_in_degrees():
    px2deg = 0.025
    x = np.array([0.0, 4.0] * 5) * px2deg
    rms, sd = metrics.segment_precision(x, np.zeros(10), np.zeros(10, int), np.ones(10, bool))
    assert (rms, sd) == pytest.approx((4 * px2deg, 2 * px2deg))


def test_rms_bridges_neither_gaps_nor_fixations():
    x = np.array([0.0, 1.0, 2.0, 500.0, 3.0, 4.0, 5.0, 900.0, 901.0, 902.0])
    usable = np.arange(10) != 3
    fix_ids = np.r_[np.zeros(7, int), np.ones(3, int)]
    rms, _sd = metrics.segment_precision(x, np.zeros(10), fix_ids, usable)
    assert rms == pytest.approx(1.0)


def test_windows_are_anchored_to_trial_onset_and_end():
    t = np.arange(0, 8001, 1000, dtype=float)
    masks = window_masks(t, duration=8000)
    assert t[masks["first"]].tolist() == [0, 1000, 2000, 3000, 4000]
    assert t[masks["last"]].tolist() == [3000, 4000, 5000, 6000, 7000, 8000]


def test_icon_offset_recovers_a_known_shift_pooled_over_trials():
    rng = np.random.default_rng(0)
    shifts, surface = accuracy.shift_grid(), 0
    for _trial in range(2):
        grid = np.array([(c, r) for c in range(8) for r in range(6)]) * 76.0
        icons = grid + rng.uniform(-30, 30, grid.shape)
        fixations = icons[rng.choice(len(icons), 25)] + [12, -20] + rng.normal(0, 3, (25, 2))
        surface = surface + accuracy.score_surface(fixations, icons, shifts)
    dx, dy, at_edge = accuracy.best_shift(surface, shifts)
    assert (dx, dy, at_edge) == (pytest.approx(12, abs=2), pytest.approx(-20, abs=2), False)


def test_mark_offset_uses_gaze_before_the_press_and_flags_first_mark():
    t = np.arange(0, 1000, 10, dtype=float)
    visible = ((t >= 300) & (t < 400)) | (t >= 700)
    x = np.where(visible, 500.0, 110.0)     # gaze jumps to the marker once it is shown
    trial = pd.DataFrame({"t": t, "marker_visible": visible, "left_x": x, "left_y": 100.0,
                          "right_x": np.nan, "right_y": np.nan})
    fixations = pd.DataFrame({"eye": "left", "start_time": [0, 500], "end_time": [450, 990]})
    targets = pd.DataFrame({"icon": ["icon3"], "x": [100.0], "y": [100.0]})

    rows = [r for r in accuracy.mark_offsets(trial, fixations, targets, px2deg=0.1) if r["eye"] == "left"]

    assert [r["dx"] for r in rows] == pytest.approx([1.0, 1.0])
    assert [r["is_first_on_target"] for r in rows] == [True, False]


def test_dropped_samples_from_timestamp_gaps():
    hw_time = np.array([0, 1666, 3332, 8330, 9996], dtype=float)
    assert metrics.missing_before(hw_time, 1666).tolist() == [0, 0, 0, 2, 0]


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
    pd.DataFrame(      # the same block code twice: blocks count occurrences, not codes
        {"ClockTime": [99, 104, 110, 114, 116, 120], "BioSemiCode": [101, 15, 16, 101, 15, 16]}
    ).to_csv(triggers_path, sep="\t", index=False)

    samples = load_subject_samples(str(gaze_path), str(triggers_path))

    assert samples.groupby("trial")["t"].apply(list).to_dict() == {1: [0, 2, 4, 6], 2: [0, 2, 4]}
    assert samples.groupby("trial")["block"].first().tolist() == [1, 2]
    assert samples["left_distance_cm"].iloc[0] == 65.0
    assert samples["left_trackbox_offset"].iloc[0] == 0.0


def test_marker_visible_from_mark_until_confirm_or_reject():
    codes = [np.nan, 211, np.nan, 221, np.nan, 212, 211, 231, np.nan, 211, np.nan]
    expected = [0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1]
    assert marker_visible(range(len(codes)), codes).astype(int).tolist() == expected
