"""EDA-inspired features and strictly earlier-day runner histories."""

import re

import numpy as np
import pandas as pd


KM_PER_MILE = 1.609344
# This ordered schema is saved with each model and must match at prediction time.
NUMERIC_FEATURES = [
    "age", "age_dev_sq", "distance_km", "distance_mi", "gain_ft_per_km",
    "gain_ft_per_mile", "month", "prior_starts", "prior_n",
    "prior_mean_pace", "prior_best_pace", "prior_last_pace", "days_since_prev",
    "prior_dnf_count", "prior_finish_rate", "same_distance_finish_rate",
    "starts_last_365_days", "days_since_last_start", "same_distance_mean_pace",
    "same_distance_last_pace", "same_distance_weighted_pace",
    "race_prior_n", "race_last_pace",
    "high_f", "low_f", "humidity_pct", "precip_in", "max_wind_mph", "heat_index_f",
]
CATEGORICAL_FEATURES = ["dist_class", "gender", "age_bucket"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def parse_race_day(value):
    """Parse the starting date of the race-date strings used in the EDA."""
    match = re.search(
        r"([A-Za-z]+)\s+(\d{1,2})(?:\s*-\s*([A-Za-z]+)?\s*(\d{1,2}))?,\s*(\d{4})",
        str(value),
    )
    if not match:
        return pd.NaT
    month, day, end_month, end_day, year = match.groups()

    def parse(month_name, day_number):
        for fmt in ("%B %d %Y", "%b %d %Y"):
            date = pd.to_datetime(f"{month_name} {day_number} {year}", format=fmt, errors="coerce")
            if pd.notna(date):
                return date
        return pd.NaT

    start = parse(month, day)
    # A range such as Dec 31-Jan 1 uses the ending year in the source date.
    if pd.notna(start) and end_month:
        end = parse(end_month, end_day)
        if pd.notna(end) and start > end:
            start -= pd.DateOffset(years=1)
    return start


def add_race_day(frame):
    """Parse each distinct date once, retaining rows with unparseable dates."""
    result = frame.copy()
    mapping = {value: parse_race_day(value) for value in result["date"].dropna().unique()}
    result["race_day"] = pd.to_datetime(result["date"].map(mapping))
    return result


def heat_index_f(temperature, humidity):
    """Calculate the EDA's National Weather Service heat-index approximation."""
    t = np.asarray(temperature, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    hi = (-42.379 + 2.04901523*t + 10.14333127*rh - 0.22475541*t*rh
          - 0.00683783*t*t - 0.05481717*rh*rh + 0.00122874*t*t*rh
          + 0.00085282*t*rh*rh - 0.00000199*t*t*rh*rh)
    # Apply low/high-humidity adjustments, or use temperature for cooler conditions.
    low = (rh < 13) & (t >= 80) & (t <= 112)
    hi = np.where(low, hi - ((13-rh)/4) * np.sqrt(np.maximum(0, (17-np.abs(t-95))/17)), hi)
    high = (rh > 85) & (t >= 80) & (t <= 87)
    hi = np.where(high, hi + ((rh-85)/10) * ((87-t)/5), hi)
    simple = 0.5 * (t + 61.0 + (t-68.0)*1.2 + rh*0.094)
    return np.where(np.isnan(t) | np.isnan(rh), np.nan, np.where((simple+t)/2 < 80, t, hi))


def add_course_features(frame):
    """Add course, age and calendar fields without using current outcomes."""
    result = frame.copy()
    for column in ("age", "distance_km", "gain_ft_num"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["gender"] = result["gender"].astype("string").str.upper()
    valid_age = result["age"].where(result["age"].between(16, 85))
    result["age_dev_sq"] = (valid_age - 29) ** 2
    bucket_start = (valid_age // 5 * 5).astype("Int64")
    result["age_bucket"] = bucket_start.astype("string") + "-" + (bucket_start + 4).astype("string")
    result["distance_mi"] = result["distance_km"] / KM_PER_MILE
    result["gain_ft_per_km"] = result["gain_ft_num"] / result["distance_km"].where(result["distance_km"] > 0)
    result["gain_ft_per_mile"] = result["gain_ft_num"] / result["distance_mi"].where(result["distance_mi"] > 0)
    result = add_race_day(result)
    result["month"] = result["race_day"].dt.month
    return result


def add_weather_features(frame, weather, mean_high_f=None):
    """Join historical observations as an imperfect proxy for forecast inputs."""
    weather = weather.drop_duplicates(["race", "date"]).drop(columns=["location"], errors="ignore")
    result = frame.merge(weather, on=["race", "date"], how="left", validate="many_to_one")
    result["heat_index_f"] = heat_index_f(result["high_f"], result["humidity_pct"])
    if mean_high_f is not None:
        result["temp_dev_sq"] = (result["high_f"] - mean_high_f) ** 2
    return result


def add_outcome_features(finishers, reference_medians=None):
    """Add EDA pace and optional relative-time fields; never use as predictors."""
    result = finishers.copy()
    result["pace_min_km"] = result["time_hr"] * 60 / result["distance_km"]
    result["pace_min_mile"] = result["time_hr"] * 60 / result["distance_mi"]
    if reference_medians is not None:
        result = result.merge(
            reference_medians.rename("reference_time").reset_index(),
            on=["dist_class", "gender"], how="left", validate="many_to_one",
        )
        result["rel_time"] = result["time_hr"] / result["reference_time"]
    return result


def _prior_join(rows, daily, keys, values):
    """Attach the latest history strictly before the row's race day."""
    result = rows.copy()
    result["_row_order"] = np.arange(len(result))
    valid = result.dropna(subset=keys + ["race_day"])
    if daily.empty or valid.empty:
        for value in values:
            result[value] = np.nan
        return result.drop(columns="_row_order")
    daily = daily.rename(columns={"race_day": "history_day"})
    # A backward as-of join selects the latest *earlier* date, never the race day.
    joined = pd.merge_asof(
        valid.sort_values("race_day"),
        daily.sort_values("history_day"),
        left_on="race_day", right_on="history_day", by=keys,
        direction="backward", allow_exact_matches=False,
    )
    joined = joined.set_index("_row_order")
    result = result.set_index("_row_order")
    for value in values:
        result[value] = joined[value].reindex(result.index)
    return result.reset_index(drop=True)


def add_history_features(rows, all_results, finishers, reference_medians=None):
    """Add prior starts and finish history; same-day results are never included.

    Optional distance/gender reference medians also produce the EDA's relative
    history fields. Their reference period must be chosen by the caller.
    """
    # Aggregate starts by day before cumulative sums, so same-day ordering is irrelevant.
    starts = all_results.loc[all_results["status"].isin([1, 2, 6])].copy()
    starts = add_race_day(starts).dropna(subset=["participant_id", "dist_class", "race_day"])
    starts = starts.drop_duplicates(["event", "participant_id"])
    daily = (starts.groupby(["participant_id", "dist_class", "race_day"], observed=True)
             .size().rename("count").reset_index().sort_values("race_day"))
    daily["prior_starts"] = daily.groupby(["participant_id", "dist_class"], observed=True)["count"].cumsum()
    result = _prior_join(rows, daily, ["participant_id", "dist_class"], ["prior_starts"])

    starts["recorded_finish"] = starts["status"].isin([1, 6]).astype(int)
    starts["recorded_dnf"] = (starts["status"] == 2).astype(int)
    all_daily = (starts.groupby(["participant_id", "race_day"], observed=True)
                 .agg(count=("status", "size"), finishes=("recorded_finish", "sum"),
                      dnfs=("recorded_dnf", "sum"))
                 .reset_index().sort_values("race_day"))
    all_group = all_daily.groupby("participant_id", observed=True)
    all_daily["total_starts"] = all_group["count"].cumsum()
    all_daily["total_finishes"] = all_group["finishes"].cumsum()
    all_daily["prior_dnf_count"] = all_group["dnfs"].cumsum()
    all_daily["last_start_day"] = all_daily["race_day"]
    result = _prior_join(result, all_daily, ["participant_id"],
                         ["total_starts", "total_finishes", "prior_dnf_count", "last_start_day"])
    result["prior_finish_rate"] = result["total_finishes"] / result["total_starts"]
    result["days_since_last_start"] = (result["race_day"] - pd.to_datetime(result["last_start_day"])).dt.days
    # Subtract starts before the inclusive 365-day window from all prior starts.
    window_rows = result[["participant_id", "race_day"]].copy()
    window_rows["race_day"] = window_rows["race_day"] - pd.Timedelta(days=365)
    before_window = _prior_join(window_rows, all_daily, ["participant_id"], ["total_starts"])
    result["starts_last_365_days"] = result["total_starts"].fillna(0) - before_window["total_starts"].fillna(0)
    result = result.drop(columns=["total_starts", "total_finishes", "last_start_day"])

    distance_daily = (starts.groupby(["participant_id", "dist_class", "race_day"], observed=True)
                      .agg(count=("status", "size"), finishes=("recorded_finish", "sum"))
                      .reset_index().sort_values("race_day"))
    distance_group = distance_daily.groupby(["participant_id", "dist_class"], observed=True)
    distance_daily["distance_starts"] = distance_group["count"].cumsum()
    distance_daily["distance_finishes"] = distance_group["finishes"].cumsum()
    result = _prior_join(result, distance_daily, ["participant_id", "dist_class"],
                         ["distance_starts", "distance_finishes"])
    result["same_distance_finish_rate"] = result["distance_finishes"] / result["distance_starts"]
    result = result.drop(columns=["distance_starts", "distance_finishes"])

    # Pace histories use plausible finishers; finish rates above use recorded statuses.
    history = add_course_features(finishers)
    history = add_outcome_features(history, reference_medians).dropna(subset=["participant_id", "race_day"])
    # Weights double every 730 days, equivalent to a 730-day recency half-life.
    history["pace_weight"] = np.exp2(
        (history["race_day"] - pd.Timestamp("1970-01-01")).dt.days / 730.0
    )
    history["weighted_pace"] = history["pace_min_mile"] * history["pace_weight"]
    pace_daily = (history.groupby(["participant_id", "dist_class", "race_day"], observed=True)
                  .agg(pace_count=("pace_min_mile", "count"), pace_sum=("pace_min_mile", "sum"),
                       same_distance_last_pace=("pace_min_mile", "median"),
                       weight_sum=("pace_weight", "sum"), weighted_sum=("weighted_pace", "sum"))
                  .reset_index().sort_values("race_day"))
    pace_group = pace_daily.groupby(["participant_id", "dist_class"], observed=True)
    pace_daily["same_distance_mean_pace"] = pace_group["pace_sum"].cumsum() / pace_group["pace_count"].cumsum()
    pace_daily["same_distance_weighted_pace"] = (
        pace_group["weighted_sum"].cumsum() / pace_group["weight_sum"].cumsum()
    )
    result = _prior_join(result, pace_daily, ["participant_id", "dist_class"],
                         ["same_distance_mean_pace", "same_distance_last_pace",
                          "same_distance_weighted_pace"])
    daily = (history.groupby(["participant_id", "race_day"], observed=True)
             .agg(count=("pace_min_mile", "size"), total=("pace_min_mile", "sum"),
                  best=("pace_min_mile", "min"), last=("pace_min_mile", "median"))
             .reset_index().sort_values("race_day"))
    group = daily.groupby("participant_id", observed=True)
    daily["prior_n"] = group["count"].cumsum()
    daily["prior_mean_pace"] = group["total"].cumsum() / daily["prior_n"]
    daily["prior_best_pace"] = group["best"].cummin()
    daily["prior_last_pace"] = daily["last"]
    daily["previous_day"] = daily["race_day"]
    values = ["prior_n", "prior_mean_pace", "prior_best_pace", "prior_last_pace", "previous_day"]
    # Relative-time fields are optional EDA features, not current model inputs.
    if reference_medians is not None:
        relative = (history.groupby(["participant_id", "race_day"], observed=True)
                    .agg(rel_count=("rel_time", "count"), rel_sum=("rel_time", "sum"),
                         rel_best=("rel_time", "min"), rel_last=("rel_time", "median"))
                    .reset_index().sort_values("race_day"))
        group_rel = relative.groupby("participant_id", observed=True)
        relative["prior_mean_rel"] = group_rel["rel_sum"].cumsum() / group_rel["rel_count"].cumsum().replace(0, np.nan)
        relative["prior_best_rel"] = group_rel["rel_best"].cummin()
        relative["prior_last_rel"] = relative["rel_last"]
        daily = daily.merge(relative[["participant_id", "race_day", "prior_mean_rel", "prior_best_rel", "prior_last_rel"]],
                            on=["participant_id", "race_day"], validate="one_to_one")
        values += ["prior_mean_rel", "prior_best_rel", "prior_last_rel"]
    result = _prior_join(
        result, daily, ["participant_id"], values,
    )
    result["days_since_prev"] = (result["race_day"] - pd.to_datetime(result["previous_day"])).dt.days
    race_daily = (history.dropna(subset=["race"])
                  .groupby(["participant_id", "race", "race_day"], observed=True)
                  .agg(count=("pace_min_mile", "size"), race_last_pace=("pace_min_mile", "median"))
                  .reset_index().sort_values("race_day"))
    race_daily["race_prior_n"] = race_daily.groupby(["participant_id", "race"], observed=True)["count"].cumsum()
    result = _prior_join(result, race_daily, ["participant_id", "race"], ["race_prior_n", "race_last_pace"])
    # An identified runner with no earlier records has zero counts, not zero pace.
    known = result["participant_id"].notna() & result["race_day"].notna()
    result.loc[known, "prior_starts"] = result.loc[known, "prior_starts"].fillna(0)
    result.loc[known, "prior_n"] = result.loc[known, "prior_n"].fillna(0)
    result.loc[known, "prior_dnf_count"] = result.loc[known, "prior_dnf_count"].fillna(0)
    result.loc[~known, "starts_last_365_days"] = np.nan
    known_race = known & result["race"].notna()
    result.loc[known_race, "race_prior_n"] = result.loc[known_race, "race_prior_n"].fillna(0)
    return result.drop(columns="previous_day")


def build_training_features(rows, all_results, finishers, weather=None):
    """Build model features from cleaned rows and earlier observed results."""
    result = add_history_features(add_course_features(rows), all_results, finishers)
    if weather is not None:
        result = add_weather_features(result, weather)
    else:
        for column in ("high_f", "low_f", "humidity_pct", "precip_in", "max_wind_mph", "heat_index_f"):
            result[column] = np.nan
    return result