"""Shared reader for the project's complete restaurant inspection history."""

from pathlib import Path

import pandas as pd
from data.split_file import merge_file


DATA_DIR = Path(__file__).resolve().parent
INSPECTION_COLUMNS = [
    "CAMIS",
    "DBA",
    "BORO",
    "CUISINE DESCRIPTION",
    "INSPECTION DATE",
    "INSPECTION TYPE",
    "VIOLATION CODE",
    "VIOLATION DESCRIPTION",
    "CRITICAL FLAG",
    "Latitude",
    "Longitude",
    "SCORE",
]


def load_inspection_data(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Read required columns from the full CSV or its two stored file parts."""
    data_dir = Path(data_dir)
    full_csv = data_dir / "all_inspections.csv"
    part1 = data_dir / "all_inspections.csv.part1"
    part2 = data_dir / "all_inspections.csv.part2"

    if full_csv.is_file():
        return pd.read_csv(
            full_csv,
            usecols=INSPECTION_COLUMNS,
            low_memory=False,
            dtype={"CAMIS": "string", "VIOLATION CODE": "string"},
        )
    if not (part1.is_file() and part2.is_file()):
        raise FileNotFoundError(
            "Could not find all_inspections.csv or both .part1/.part2 files "
            f"in {data_dir}. Do not substitute recent_inspections.csv."
        )

    return merge_file(
        part1,
        part2,
        usecols=INSPECTION_COLUMNS,
        low_memory=False,
        dtype={"CAMIS": "string", "VIOLATION CODE": "string"},
    )
