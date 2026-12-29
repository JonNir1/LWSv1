"""Trigger-log parsing: action classification and trial-boundary detection.

Covers CODE_REVIEW findings C2, C3, M4, M17 and H5. Trial boundaries are exercised through
`_align_triggers_and_gaze` rather than `_is_between_triggers` directly, so the tests cover the derived
`trial` / `block` columns the rest of the pipeline actually consumes.
"""

import pandas as pd
import pytest

from data_models.LWSEnums import SubjectActionCategoryEnum
from data_models.parse.triggers_and_gaze import (
    _ExperimentTriggerEnum as Trg,
    _align_triggers_and_gaze,
    _read_triggers,
)


def write_trigger_log(tmp_path, trigger_codes: list[int], times: list[float] | None = None) -> str:
    """Write a tab-separated trigger log in the E-Prime export format `_read_triggers` expects."""
    times = times if times is not None else [100.0 * (i + 1) for i in range(len(trigger_codes))]
    path = tmp_path / "triggers.txt"
    pd.DataFrame({"ClockTime": times, "BioSemiCode": trigger_codes}).to_csv(path, sep="\t", index=False)
    return str(path)


def actions_of(triggers: pd.DataFrame) -> list[SubjectActionCategoryEnum]:
    """Non-NO_ACTION actions, in time order."""
    acts = triggers["action"].dropna()
    return [SubjectActionCategoryEnum(a) for a in acts if a != SubjectActionCategoryEnum.NO_ACTION]


class TestActionClassification:
    def test_mark_and_confirm(self, tmp_path):
        path = write_trigger_log(tmp_path, [Trg.START_RECORD, Trg.SPACE_ACT, Trg.CONFIRM_ACT, Trg.STOP_RECORD])
        assert actions_of(_read_triggers(path)) == [SubjectActionCategoryEnum.MARK_AND_CONFIRM]

    def test_mark_and_reject(self, tmp_path):
        path = write_trigger_log(tmp_path, [Trg.START_RECORD, Trg.SPACE_ACT, Trg.NOT_CONFIRM_ACT, Trg.STOP_RECORD])
        assert actions_of(_read_triggers(path)) == [SubjectActionCategoryEnum.MARK_AND_REJECT]

    def test_mark_only_is_recorded(self, tmp_path):
        """Subject marks a target but the trial ends before they confirm."""
        path = write_trigger_log(tmp_path, [Trg.START_RECORD, Trg.SPACE_ACT, Trg.STIMULUS_OFF, Trg.STOP_RECORD])
        assert actions_of(_read_triggers(path)) == [SubjectActionCategoryEnum.MARK_ONLY]

    def test_attempted_mark_without_pending_mark(self, tmp_path):
        """A rejected space press with no preceding successful mark is an event in its own right."""
        path = write_trigger_log(tmp_path, [Trg.START_RECORD, Trg.SPACE_NO_ACT, Trg.STOP_RECORD])
        assert actions_of(_read_triggers(path)) == [SubjectActionCategoryEnum.ATTEMPTED_MARK]

    def test_attempted_mark_does_not_clobber_pending_mark(self, tmp_path):
        """Space pressed twice before confirming: both the rejected press and the confirmed mark should survive."""
        path = write_trigger_log(
            tmp_path, [Trg.START_RECORD, Trg.SPACE_ACT, Trg.SPACE_NO_ACT, Trg.CONFIRM_ACT, Trg.STOP_RECORD]
        )
        assert sorted(actions_of(_read_triggers(path))) == sorted(
            [SubjectActionCategoryEnum.MARK_AND_CONFIRM, SubjectActionCategoryEnum.ATTEMPTED_MARK]
        )

    def test_mark_at_row_zero(self, tmp_path):
        """A trigger log whose very first row is a key press."""
        path = write_trigger_log(tmp_path, [Trg.SPACE_ACT, Trg.SPACE_ACT, Trg.CONFIRM_ACT])
        # two SPACE_ACTs in a row must trip the "follows previous" assertion, whichever row they sit on
        with pytest.raises(AssertionError):
            _read_triggers(path)


def align(trigger_codes: list[int], with_block: bool = True) -> pd.DataFrame:
    """Run `_align_triggers_and_gaze` over a trigger sequence with one interleaved gaze sample per trigger.

    A BLOCK_1 trigger is prepended by default, matching real logs; `test_no_block_trigger` covers its absence.

    Returns the gaze frame, whose `trial` column carries the derived trial boundaries.
    """
    if with_block:
        trigger_codes = [Trg.BLOCK_1, *trigger_codes]
    times = [100.0 * (i + 1) for i in range(len(trigger_codes))]
    triggers = pd.DataFrame(
        {
            "time": times,
            "trigger": [Trg(c) for c in trigger_codes],
            "action": pd.array([SubjectActionCategoryEnum.NO_ACTION] * len(times), dtype="Int64"),
        }
    )
    # one gaze sample 1 ms after each trigger, so gaze rows fall strictly inside the trigger-defined segments
    gaze = pd.DataFrame(
        {
            "time": [t + 1 for t in times],
            "left_x": 500.0, "left_y": 500.0, "left_pupil": 3.0,
            "right_x": 505.0, "right_y": 500.0, "right_pupil": 3.0,
            "image_num": 1, "condition": "color",
        }
    )
    _, aligned_gaze = _align_triggers_and_gaze(triggers, gaze)
    return aligned_gaze


class TestTrialBoundaries:
    def test_no_block_trigger(self):
        """A trigger log with no BLOCK trigger should still align, not crash on a cleanup `del`."""
        gaze = align([Trg.STIMULUS_ON, Trg.STIMULUS_OFF], with_block=False)
        assert gaze["trial"].dropna().unique().tolist() == [1]

    def test_repeated_block_codes_are_counted_in_order(self):
        """Block codes alternate within a session, so a repeated code starts a new block."""
        trial = [Trg.STIMULUS_ON, Trg.STIMULUS_OFF]
        codes = [*trial, Trg.BLOCK_1, *trial, Trg.BLOCK_2, *trial, Trg.BLOCK_1, *trial, Trg.BLOCK_2, *trial]
        gaze = align(codes, with_block=False)
        blocks = gaze.dropna(subset="trial").groupby("trial")["block"].first()
        assert blocks.index.tolist() == [1, 2, 3, 4, 5]
        assert pd.isna(blocks[1]), "a trial before the first block trigger has no block"
        assert blocks.loc[2:].tolist() == [1, 2, 3, 4]

    def test_balanced(self):
        gaze = align([Trg.NULL, Trg.STIMULUS_ON, Trg.NULL, Trg.STIMULUS_OFF, Trg.NULL])
        assert gaze["trial"].dropna().unique().tolist() == [1]

    def test_two_balanced_trials(self):
        gaze = align([Trg.STIMULUS_ON, Trg.STIMULUS_OFF, Trg.NULL, Trg.STIMULUS_ON, Trg.STIMULUS_OFF])
        assert gaze["trial"].dropna().unique().tolist() == [1, 2]

    def test_unclosed_final_trial_is_kept(self):
        """The last STIMULUS_ON never gets its STIMULUS_OFF, but the data is there.

        The real case - subjects 38, 42, 43 and 44 - runs a full trial and only loses the closing trigger, so the
        segment is closed at the last recorded sample rather than discarded.
        """
        with pytest.warns(RuntimeWarning, match="closing the segment"):
            gaze = align([Trg.STIMULUS_ON, Trg.STIMULUS_OFF, Trg.NULL, Trg.STIMULUS_ON, Trg.NULL])
        assert gaze["trial"].dropna().unique().tolist() == [1, 2], "the trailing trial must be recovered"

    def test_unclosed_final_trial_can_be_dropped(self):
        """`close_trailing=False` keeps the old conservative behaviour for callers that want it."""
        from data_models.parse.triggers_and_gaze import _is_between_triggers

        trigs = pd.Series([Trg.STIMULUS_ON, Trg.STIMULUS_OFF, Trg.NULL, Trg.STIMULUS_ON])
        with pytest.warns(RuntimeWarning, match="dropped"):
            marked = _is_between_triggers(trigs, Trg.STIMULUS_ON, Trg.STIMULUS_OFF, close_trailing=False)
        assert marked.tolist() == [True, True, False, False]

    def test_dropped_end_trigger_does_not_merge_trials(self):
        """A dropped STIMULUS_OFF must not merge two trials into one long one.

        Does not occur in this dataset (see `_is_between_triggers`); handled defensively.
        """
        with pytest.warns(RuntimeWarning, match="still open"):
            gaze = align([Trg.STIMULUS_ON, Trg.NULL, Trg.STIMULUS_ON, Trg.STIMULUS_OFF])
        in_trial = gaze["trial"].notna().tolist()
        assert in_trial[1] is False, "the gap between the two trials must not be marked as in-trial"
