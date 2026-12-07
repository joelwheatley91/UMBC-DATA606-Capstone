"""Prepare race lookup options from the existing catalog and elevations."""

import math

import pandas as pd

from src.data.clean_data import classify_distance


WEATHER_FIELDS = {
    "high_f": (-100.0, 160.0),
    "low_f": (-100.0, 160.0),
    "humidity_pct": (0.0, 100.0),
    "precip_in": (0.0, None),
    "max_wind_mph": (0.0, None),
}


def race_catalog(races, elevations):
    """Combine race lookup labels with known course distance and gain."""
    races = races[["race", "distance", "km"]].drop_duplicates(["race", "distance"]).copy()
    elevations = elevations[["race", "distance", "distance_km", "gain_ft"]].copy()
    if elevations.duplicated(["race", "distance"]).any():
        raise ValueError("Elevation data contains duplicate race and distance entries.")
    catalog = races.merge(elevations, on=["race", "distance"], how="left", validate="one_to_one")
    # Use the race catalog distance when the elevation table has no distance.
    catalog["distance_km"] = pd.to_numeric(catalog["distance_km"], errors="coerce").fillna(
        pd.to_numeric(catalog["km"], errors="coerce")
    )
    catalog["gain_ft"] = pd.to_numeric(catalog["gain_ft"], errors="coerce")
    catalog.loc[catalog["gain_ft"] < 0, "gain_ft"] = float("nan")
    catalog["dist_class"] = catalog["distance_km"].map(classify_distance)
    return catalog.dropna(subset=["race", "distance", "dist_class"]).sort_values(["race", "distance"]).reset_index(drop=True)


def historical_weather_medians(weather, race, before):
    """Return field medians and observed race-day count before the cutoff."""
    required = {"race", "day", *WEATHER_FIELDS}
    missing = required - set(weather.columns)
    if missing:
        raise ValueError(f"Weather data is missing columns: {', '.join(sorted(missing))}")
    if not isinstance(race, str) or not race.strip():
        raise ValueError("A race name is required for historical weather.")
    cutoff = pd.Timestamp(before)
    if pd.isna(cutoff):
        raise ValueError("A valid weather cutoff date is required.")
    matches = weather["race"].astype("string").str.strip().str.casefold().eq(race.strip().casefold()).fillna(False)
    rows = weather.loc[matches, ["day", *WEATHER_FIELDS]].copy()
    rows["day"] = pd.to_datetime(rows["day"], errors="raise")
    rows = rows.loc[rows["day"].notna() & (rows["day"] < cutoff)]
    if rows["day"].duplicated().any():
        raise ValueError(f"Weather data has duplicate days for race {race!r}.")
    for field, (minimum, maximum) in WEATHER_FIELDS.items():
        rows[field] = pd.to_numeric(rows[field], errors="raise")
        values = rows[field].dropna()
        if any(not math.isfinite(value) or value < minimum or
               (maximum is not None and value > maximum) for value in values):
            raise ValueError(f"Historical weather field {field} has invalid values for race {race!r}.")
    observed = rows[list(WEATHER_FIELDS)].notna().any(axis=1)
    medians = rows[list(WEATHER_FIELDS)].median()
    return {
        field: None if pd.isna(medians[field]) else float(medians[field])
        for field in WEATHER_FIELDS
    }, int(observed.sum())
