"""Prepare runner profiles and predict using locally trained artifacts."""

import math
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd

from src.data.clean_data import TARGETS, classify_distance
from src.features.build_features import MODEL_FEATURES, add_course_features, add_history_features, add_race_day, heat_index_f
from src.models.common import model_inputs


# These optional values may be provided by a manual profile; pace is min/mile.
HISTORY_FIELDS = (
    "prior_starts", "prior_n", "prior_mean_pace", "prior_best_pace",
    "prior_last_pace", "days_since_prev",
    "prior_dnf_count", "prior_finish_rate", "same_distance_finish_rate",
    "starts_last_365_days", "days_since_last_start", "same_distance_mean_pace",
    "same_distance_last_pace", "same_distance_weighted_pace", "race_prior_n", "race_last_pace",
)


def find_runners(results, firstname, lastname):
    """Find exact, case-insensitive name matches; return one candidate per ID.

    Pass cleaned target-distance results, not finisher-only rows. Results with
    no participant ID cannot be selected because their histories cannot be
    reliably matched.
    """
    if not isinstance(firstname, str) or not firstname.strip():
        raise ValueError("A first name is required.")
    if not isinstance(lastname, str) or not lastname.strip():
        raise ValueError("A last name is required.")
    first = results["firstname"].astype("string").str.strip().str.casefold()
    last = results["lastname"].astype("string").str.strip().str.casefold()
    matches = results.loc[
        first.eq(firstname.strip().casefold()).fillna(False)
        & last.eq(lastname.strip().casefold()).fillna(False)
        & results["participant_id"].notna()
    ]
    if matches.empty:
        return pd.DataFrame(columns=["participant_id", "firstname", "lastname", "city", "state",
                                     "age", "race_day", "matching_results"])
    dated = add_race_day(matches)
    dated["age"] = pd.to_numeric(dated["age"], errors="coerce")
    dated.loc[~dated["age"].between(16, 85), "age"] = np.nan
    counts = dated.groupby("participant_id").size().rename("matching_results")
    latest = (dated.sort_values("race_day", ascending=False, na_position="last")
              .drop_duplicates("participant_id"))
    latest = latest.merge(counts, left_on="participant_id", right_index=True)
    return (latest[["participant_id", "firstname", "lastname", "city", "state",
                    "age", "race_day", "matching_results"]]
            .sort_values(["lastname", "firstname", "participant_id"]).reset_index(drop=True))


def _number(value, name, minimum, maximum=None, integer=False):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{name} must be finite and {bounds}.")
    if integer and not number.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    return int(number) if integer else number


def runner_demographic_defaults(participant_id, results, race_date, as_of=None):
    """Suggest race-day age and recorded gender from dated, earlier results."""
    participant_id = _number(participant_id, "participant_id", 1, integer=True)
    if participant_id is None:
        raise ValueError("participant_id is required.")
    race_day = pd.Timestamp(race_date)
    today = pd.Timestamp(date.today() if as_of is None else as_of)
    if pd.isna(race_day) or pd.isna(today):
        raise ValueError("Race date and as-of date must be valid.")
    runner_results = results.loc[results["participant_id"] == participant_id].copy().reset_index(drop=True)
    if runner_results.empty:
        raise ValueError("participant_id was not found in the cleaned results.")
    dated = add_race_day(runner_results)
    dated = dated.loc[dated["race_day"] < min(race_day.normalize(), today.normalize())]

    ages = pd.to_numeric(dated["age"], errors="coerce")
    valid_ages = dated.loc[ages.between(16, 85) & ages.mod(1).eq(0)].copy()
    age = None
    if not valid_ages.empty:
        latest_day = valid_ages["race_day"].max()
        latest_ages = pd.to_numeric(
            valid_ages.loc[valid_ages["race_day"] == latest_day, "age"]
        ).unique()
        if len(latest_ages) == 1:
            estimate = int(latest_ages[0]) + race_day.year - latest_day.year
            if 16 <= estimate <= 85:
                age = estimate

    genders = dated["gender"].astype("string").str.strip().str.upper()
    recorded = dated.loc[genders.notna() & genders.ne("")].copy()
    gender = None
    if not recorded.empty:
        latest_day = recorded["race_day"].max()
        latest_genders = genders.loc[recorded.index[recorded["race_day"] == latest_day]].unique()
        if len(latest_genders) == 1 and latest_genders[0] in ("F", "M"):
            gender = str(latest_genders[0])
    return age, gender


def _profile_row(race_date, dist_class, distance_km, gain_ft, age, gender, race):
    """Validate race and runner inputs and derive the common course features."""
    if not isinstance(race_date, str):
        raise ValueError("race_date must be a date string in YYYY-MM-DD format.")
    try:
        day = pd.to_datetime(race_date, format="%Y-%m-%d", errors="raise")
    except ValueError as exc:
        raise ValueError("race_date must be a valid date in YYYY-MM-DD format.") from exc
    if pd.isna(day) or day.strftime("%Y-%m-%d") != race_date:
        raise ValueError("race_date must be a valid date in YYYY-MM-DD format.")
    if dist_class not in TARGETS:
        raise ValueError(f"dist_class must be one of {', '.join(TARGETS)}.")
    distance_km = _number(distance_km, "distance_km", 1)
    if distance_km is None or classify_distance(distance_km) != dist_class:
        raise ValueError("distance_km must match the selected distance class and its EDA tolerance.")
    gain_ft = _number(gain_ft, "gain_ft", 0)
    age = _number(age, "age", 16, 85, integer=True)
    if gender is not None:
        if not isinstance(gender, str) or gender.strip().upper() not in ("M", "F"):
            raise ValueError("gender must be M, F, or None for unknown.")
        gender = gender.strip().upper()
    if race is not None and (not isinstance(race, str) or not race.strip()):
        raise ValueError("race must be a non-empty name or None.")
    row = pd.DataFrame([{
        "date": day.strftime("%B %d, %Y"), "race": race, "dist_class": dist_class,
        "distance_km": distance_km, "gain_ft_num": gain_ft, "age": age, "gender": gender,
    }])
    return add_course_features(row)


def add_estimated_weather(features, weather=None):
    """Attach estimated race-day weather in the same units used in training."""
    fields = {
        "high_f": (-100, 160), "low_f": (-100, 160), "humidity_pct": (0, 100),
        "precip_in": (0, None), "max_wind_mph": (0, None),
    }
    if weather is None:
        weather = {}
    if not isinstance(weather, dict):
        raise ValueError("weather must be a dictionary.")
    unknown = set(weather) - set(fields)
    if unknown:
        raise ValueError(f"Unknown weather fields: {', '.join(sorted(unknown))}")
    values = {key: _number(weather.get(key), key, *bounds) for key, bounds in fields.items()}
    if values["low_f"] is not None and values["high_f"] is not None and values["low_f"] > values["high_f"]:
        raise ValueError("low_f cannot exceed high_f.")
    result = features.copy()
    for key, value in values.items():
        result[key] = np.nan if value is None else value
    result["heat_index_f"] = heat_index_f(result["high_f"], result["humidity_pct"])
    return result


def manual_profile(race_date, dist_class, distance_km, gain_ft=None, age=None,
                   gender=None, history=None, race=None, weather=None):
    """Create one model-ready profile; omitted history remains unknown, not zero.

    Pace values are minutes per mile. prior_n counts qualifying finishes across
    target distances; prior_starts counts starts at the selected distance.
    """
    result = _profile_row(race_date, dist_class, distance_km, gain_ft, age, gender, race)
    if history is None:
        history = {}
    if not isinstance(history, dict):
        raise ValueError("history must be a dictionary of prior-history fields.")
    unknown = set(history) - set(HISTORY_FIELDS)
    if unknown:
        raise ValueError(f"Unknown history fields: {', '.join(sorted(unknown))}")
    values = {}
    for key in HISTORY_FIELDS:
        integer = key in ("prior_starts", "prior_n", "days_since_prev", "prior_dnf_count",
                          "starts_last_365_days", "days_since_last_start", "race_prior_n")
        rate = key in ("prior_finish_rate", "same_distance_finish_rate")
        minimum = 1 if key in ("days_since_prev", "days_since_last_start") else (0 if integer or rate else 0.000001)
        values[key] = _number(history.get(key), key, minimum, maximum=1 if rate else None, integer=integer)
    # Reject contradictory history rather than silently treating unknowns as zeros.
    if values["prior_n"] == 0 and any(values[key] is not None for key in (
        "prior_mean_pace", "prior_best_pace", "prior_last_pace", "days_since_prev", "same_distance_mean_pace",
        "same_distance_last_pace", "same_distance_weighted_pace", "race_last_pace"
    )):
        raise ValueError("Finish history cannot be supplied when prior_n is zero.")
    if values["prior_n"] == 0 and values["race_prior_n"] not in (None, 0):
        raise ValueError("Same-race finishes cannot be supplied when prior_n is zero.")
    if values["prior_starts"] == 0 and any(values[key] is not None for key in (
        "same_distance_finish_rate", "same_distance_mean_pace", "same_distance_last_pace",
        "same_distance_weighted_pace"
    )):
        raise ValueError("Same-distance finish rate or pace cannot be supplied when prior_starts is zero.")
    if values["race_prior_n"] == 0 and values["race_last_pace"] is not None:
        raise ValueError("Same-race pace cannot be supplied when race_prior_n is zero.")
    if values["race_prior_n"] is not None and values["prior_n"] is not None and values["race_prior_n"] > values["prior_n"]:
        raise ValueError("race_prior_n cannot exceed prior_n.")
    best = values["prior_best_pace"]
    if best is not None and any(values[key] is not None and best > values[key]
                                for key in ("prior_mean_pace", "prior_last_pace")):
        raise ValueError("prior_best_pace cannot exceed prior_mean_pace or prior_last_pace.")
    for key, value in values.items():
        result[key] = np.nan if value is None else value
    return add_estimated_weather(result, weather)[MODEL_FEATURES]


def runner_profile(participant_id, results, finishers, race_date, dist_class, distance_km,
                   gain_ft=None, age=None, gender=None, race=None, weather=None):
    """Build a selected runner's profile from strictly earlier cleaned results.

    Demographics are explicit inputs rather than inferred from historical or
    future records. Results with unparseable dates are excluded with a warning.
    """
    participant_id = _number(participant_id, "participant_id", 1, integer=True)
    if participant_id is None:
        raise ValueError("participant_id is required.")
    result = _profile_row(race_date, dist_class, distance_km, gain_ft, age, gender, race)
    runner_results = results.loc[results["participant_id"] == participant_id].copy()
    if runner_results.empty:
        raise ValueError("participant_id was not found in the cleaned results.")
    runner_finishers = finishers.loc[finishers["participant_id"] == participant_id].copy()
    parsed = add_race_day(runner_results)
    missing = int(parsed["race_day"].isna().sum())
    if missing:
        warnings.warn(f"{missing} runner result(s) have unparseable dates and cannot be used as history.",
                      UserWarning, stacklevel=2)
    result["participant_id"] = participant_id
    result["dist_class"] = pd.Categorical(result["dist_class"], categories=list(TARGETS), ordered=True)
    # Use the same feature builders as training, restricted to this runner.
    result = add_history_features(result, runner_results, runner_finishers)
    return add_estimated_weather(result, weather)[MODEL_FEATURES]


def load_model(path, expected_task):
    """Only load artifacts from trusted sources: joblib uses pickle."""
    artifact = joblib.load(path)
    if artifact["task"] != expected_task:
        raise ValueError(f"Expected {expected_task!r} model, got {artifact['task']!r}")
    if artifact.get("features") != MODEL_FEATURES:
        raise ValueError("Model features do not match the current pipeline. Retrain both models.")
    return artifact["model"]


def predict_profiles(features, dnf_model, finish_time_model):
    """Predict for rows with the same model-ready features used in training."""
    inputs = model_inputs(features)
    return pd.DataFrame(
        {
            "dnf_probability": dnf_model.predict_proba(inputs)[:, 1],
            "finish_time_hours": finish_time_model.predict(inputs),
        },
        index=features.index,
    )