"""Input and output paths for archived azimuth analyses."""

from argparse import ArgumentParser
from pathlib import Path

ARCHIVE_DIR = Path(__file__).resolve().parent


def parser(description):
    cli = ArgumentParser(description=description)
    cli.add_argument("--input-dir", type=Path, default=ARCHIVE_DIR.parents[2])
    cli.add_argument("--output-dir", type=Path, default=ARCHIVE_DIR / "outputs")
    return cli
