"""
One-time script that extracts raw, per-sample pupil time series for the BSc thesis student.

Separate from build_snapshot.py on purpose: this is raw 600Hz gaze data, not an aggregated event/visit
table, and much larger. Run from the repo root, in the main checkout's venv:
    python thesis/scripts/extract_raw_pupil.py

Reads directly from the per-subject Subject.pkl caches under cnfg.SUBJECT_OUTPUT_PATH - no re-parsing, no
eye-movement re-detection. Writes one flat pickle, thesis/data_snapshot/pupil_raw.pkl, gitignored (*.pkl) same
as the rest of the snapshot.

No cleaning, no blink-artifact removal, no trial-validity filtering, dominant eye only - same philosophy as the
rest of the snapshot: give her the raw signal, document the convention, let her decide the preprocessing.
"""
import glob
import os
import pickle

import pandas as pd

import config as cnfg
import constants as cnst
from data_models.LWSEnums import DominantEyeEnum

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "..", "data_snapshot")


def build() -> None:
    rows = []
    subject_pkls = sorted(glob.glob(os.path.join(cnfg.SUBJECT_OUTPUT_PATH, "*", "Subject.pkl")))
    if not subject_pkls:
        raise RuntimeError(f"No Subject.pkl caches found under {cnfg.SUBJECT_OUTPUT_PATH!r}.")

    for path in subject_pkls:
        with open(path, "rb") as f:
            subject = pickle.load(f)

        is_right = subject.eye == DominantEyeEnum.RIGHT
        x_col = cnst.RIGHT_X_STR if is_right else cnst.LEFT_X_STR
        y_col = cnst.RIGHT_Y_STR if is_right else cnst.LEFT_Y_STR
        pupil_col = cnst.RIGHT_PUPIL_STR if is_right else cnst.LEFT_PUPIL_STR
        label_col = cnst.RIGHT_LABEL_STR if is_right else cnst.LEFT_LABEL_STR

        for trial in subject.get_trials():
            gaze = trial.get_gaze()
            rows.append(pd.DataFrame({
                cnst.SUBJECT_STR: subject.id,
                cnst.TRIAL_STR: trial.trial_num,
                cnst.TIME_STR: gaze[cnst.TIME_STR].to_numpy(),
                cnst.X: gaze[x_col].to_numpy(),
                cnst.Y: gaze[y_col].to_numpy(),
                cnst.PUPIL_STR: gaze[pupil_col].to_numpy(),
                cnst.LABEL_STR: gaze[label_col].to_numpy(),
            }))

    pupil_raw = pd.concat(rows, axis=0, ignore_index=True)
    pupil_raw[cnst.LABEL_STR] = pupil_raw[cnst.LABEL_STR].astype("category")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "pupil_raw.pkl")
    pupil_raw.to_pickle(out_path)
    print(f"Wrote {out_path}: {len(pupil_raw)} rows, {pupil_raw[cnst.SUBJECT_STR].nunique()} subjects.")


if __name__ == "__main__":
    build()
