"""Load the raw input files used by the data science pipeline."""

from pathlib import Path

import pandas as pd


# Resolve paths from this file so loading does not depend on the terminal's directory.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
# Read only the fields needed by cleaning, features, and runner lookup.
RESULT_COLUMNS = [
    "participant_id", "firstname", "lastname", "gender", "age", "agegroup",
    "city", "state", "status", "time", "place", "gender_place", "runner_rank",
    "race", "location", "distance", "year", "date", "bib",
]


def load_results(data_dir=DATA_DIR):
    """Load the result columns used by the EDA cleaning pipeline."""
    return pd.read_parquet(Path(data_dir) / "all_results.parquet", columns=RESULT_COLUMNS)


def load_elevations(data_dir=DATA_DIR):
    """Load race distances and elevation gains."""
    return pd.read_csv(Path(data_dir) / "Race_Elevations.csv")


def load_weather(data_dir=DATA_DIR):
    """Load historical race-day weather for later analysis or feature building."""
    return pd.read_csv(Path(data_dir) / "date_weather_enriched.csv")


def load_races(data_dir=DATA_DIR):
    """Load the catalog of filtered race names and distances."""
    return pd.read_csv(Path(data_dir) / "Races" / "races_filtered.csv")