"""
Loader for the data snapshot - this is the one file you actually need, alongside the data_snapshot folder
you were given. No dependency on the LWSv1 pipeline or repo, just pandas.

Usage:
    from student_loader import load_snapshot
    data = load_snapshot("path/to/data_snapshot")
    data["visits"], data["icons"], data["eye_movements"], data["identifications"], data["metadata"]

See PROVENANCE.md in the data folder for exactly how and when this snapshot was built, and
research_questions_and_analysis_plan.md for what each table's columns mean.
"""
from pathlib import Path
from typing import Dict, Union

import pandas as pd

_TABLES = ["icons", "eye_movements", "identifications", "visits", "metadata"]


def load_snapshot(dir_path: Union[str, Path]) -> Dict[str, pd.DataFrame]:
    """Read all five tables from `dir_path` into a dict keyed by table name."""
    dir_path = Path(dir_path)
    missing = [name for name in _TABLES if not (dir_path / f"{name}.pkl").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} under {dir_path} - expected one .pkl per table: {_TABLES}"
        )
    return {name: pd.read_pickle(dir_path / f"{name}.pkl") for name in _TABLES}
