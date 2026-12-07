"""Interactive ultramarathon baseline predictions."""

import sys
import warnings
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_elevations, load_races, load_weather
from src.prediction.dnf_risk import load_risk_models, predict_risk
from src.prediction.predict import (
    find_runners, load_model, manual_profile, runner_demographic_defaults, runner_profile,
)
from src.prediction.races import WEATHER_FIELDS, historical_weather_medians, race_catalog


@st.cache_resource(show_spinner="Loading the large dataset. The first load may take several minutes...")
def load_data():
    """Cache cleaned runner lookup data and the race catalog."""
    results, finishers, _ = load_and_clean()
    return results, finishers, race_catalog(load_races(), load_elevations())


@st.cache_data(show_spinner=False)
def load_weather_history():
    """Cache historical race-day weather for editable defaults."""
    return load_weather()


@st.cache_resource
def load_models():
    """Load the two trusted artifacts that match the current feature schema."""
    return (
        load_risk_models(ROOT / "artifacts" / "dnf_risk_history.joblib"),
        load_model(ROOT / "artifacts" / "finish_time_boosting_history.joblib", "finish_time"),
    )


def optional_number(label, min_value, max_value=None, step=1.0, help=None, key=None, format=None):
    options = dict(min_value=min_value, max_value=max_value, value=None, step=step, help=help, key=key)
    if format is not None:
        options["format"] = format
    return st.number_input(label, **options)


def main():
    """Collect a runner, race, and optional forecast; then display both estimates."""
    st.set_page_config(page_title="Ultramarathon Predictor", layout="wide")
    st.title("Ultramarathon Predictor")
    st.warning(
        "Experimental estimates, not race or safety advice. DNF probabilities and risk "
        "bands are uncertain. Finish time is conditional on finishing."
    )
    try:
        results, finishers, catalog = load_data()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load race data: {exc}")
        st.stop()

    race_date = st.date_input("Race date", value=date.today())
    st.header("Runner")
    mode = st.radio("Runner source", ["Look up runner", "Enter manually"], horizontal=True)
    participant_id = None
    history = None
    if mode == "Look up runner":
        first = st.text_input("First name")
        last = st.text_input("Last name")
        if first.strip() and last.strip():
            candidates = find_runners(results, first, last)
            if candidates.empty:
                st.info("No matching runner in the cleaned results. You can enter a profile manually.")
            else:
                labels = {}
                for row in candidates.itertuples(index=False):
                    age = "unknown" if pd.isna(row.age) else str(int(row.age))
                    day = "date unknown" if pd.isna(row.race_day) else row.race_day.strftime("%Y-%m-%d")
                    label = (
                        f"{row.firstname} {row.lastname} | ID {int(row.participant_id)} | "
                        f"recorded age {age} ({day}) | {row.city or ''}, {row.state or ''}"
                    )
                    labels[label] = int(row.participant_id)
                selected_runner = st.selectbox("Select a runner", list(labels), index=None)
                if selected_runner is not None:
                    participant_id = labels[selected_runner]
                st.caption("Age is from the latest matching result, not necessarily their current age. Confirm identity.")
        else:
            st.info("Enter a first and last name to search.")
    else:
        st.text_input("Runner name (optional; not a model feature)")
        history_choice = st.selectbox(
            "Runner history",
            ["Unknown", "No prior target-distance races", "Enter history"],
        )
        if history_choice == "No prior target-distance races":
            history = {"prior_starts": 0, "prior_n": 0, "prior_dnf_count": 0,
                       "starts_last_365_days": 0, "race_prior_n": 0}
        elif history_choice == "Enter history":
            st.caption("Previous target-distance races only. Leave unknown values blank.")
            history = {
                "prior_starts": optional_number("Previous starts at selected distance", 0, step=1),
                "prior_n": optional_number("Previous finishes at target distances", 0, step=1),
                "prior_mean_pace": optional_number("Average prior pace (min/mile)", 0.01),
                "prior_best_pace": optional_number("Best prior pace (min/mile)", 0.01),
                "prior_last_pace": optional_number("Most recent prior pace (min/mile)", 0.01),
                "days_since_prev": optional_number("Days since last finish", 1, step=1),
                "prior_dnf_count": optional_number("Previous recorded DNFs", 0, step=1),
                "prior_finish_rate": optional_number("Recorded finish rate (0–1)", 0.0, 1.0, step=0.01),
                "same_distance_finish_rate": optional_number("Same-distance recorded finish rate (0–1)", 0.0, 1.0, step=0.01),
                "starts_last_365_days": optional_number("Starts in previous 365 days", 0, step=1),
                "days_since_last_start": optional_number("Days since last start", 1, step=1),
                "same_distance_mean_pace": optional_number("Mean same-distance finish pace (min/mile)", 0.01),
                "same_distance_last_pace": optional_number("Latest same-distance finish pace (min/mile)", 0.01),
                "same_distance_weighted_pace": optional_number("Recency-weighted same-distance pace (min/mile; 730-day half-life)", 0.01),
                "race_prior_n": optional_number("Previous qualifying finishes at this race (all target distances)", 0, step=1),
                "race_last_pace": optional_number("Latest finish pace at this race (min/mile; any target distance)", 0.01),
            }
    demographic_context = (mode, participant_id, race_date if participant_id is not None else None)
    if st.session_state.get("demographic_context") != demographic_context:
        suggested_age = None
        suggested_gender = None
        demographic_error = None
        if participant_id is not None and race_date is not None:
            try:
                suggested_age, suggested_gender = runner_demographic_defaults(
                    participant_id, results, race_date
                )
            except (ValueError, KeyError) as exc:
                demographic_error = str(exc)
        st.session_state["runner_age"] = suggested_age
        st.session_state["runner_gender"] = suggested_gender or "Unknown"
        st.session_state["demographic_context"] = demographic_context
        st.session_state["demographic_error"] = demographic_error
        st.session_state["demographic_missing"] = (
            suggested_age is None, suggested_gender is None
        )
    if participant_id is not None:
        st.caption(
            "Suggestions use earlier dated results and can be edited. Age is estimated by year "
            "and may be inaccurate; confirm recorded gender. Changing the runner or race date refreshes them."
        )
        if st.session_state["demographic_error"]:
            st.warning(f"Could not suggest runner demographics: {st.session_state['demographic_error']}. Enter them manually.")
        elif race_date is None:
            st.info("Enter a race date to suggest age and recorded gender.")
        else:
            age_missing, gender_missing = st.session_state["demographic_missing"]
            if age_missing or gender_missing:
                missing = " and ".join(
                    name for name, unavailable in (("age", age_missing), ("recorded gender", gender_missing))
                    if unavailable
                )
                st.info(f"No usable earlier {missing} available. Enter or confirm the information manually.")
    age = optional_number("Age on race day (16–85)", 16, 85, step=1, key="runner_age")
    gender_option = st.selectbox("Recorded gender", ["Unknown", "F", "M"], index=None, key="runner_gender")
    gender = None if gender_option == "Unknown" else gender_option

    st.header("Race")
    race_mode = st.radio("Race source", ["Look up race", "Enter manually"], horizontal=True)
    race = None
    dist_class = None
    distance_km = None
    gain_ft = None
    if race_mode == "Look up race":
        query = st.text_input("Race name")
        if query.strip():
            options = catalog[catalog["race"].str.contains(query.strip(), case=False, regex=False)]
            labels = {f"{row.race} | {row.distance} | {row.distance_km:g} km": int(i)
                      for i, row in options.iterrows()}
            if not labels:
                st.info("No matching target-distance race. You can enter the race manually.")
            else:
                choice = st.selectbox("Select race and distance", list(labels), index=None)
                if choice is not None:
                    selected = catalog.loc[labels[choice]]
                    race, dist_class, distance_km = selected["race"], selected["dist_class"], float(selected["distance_km"])
                    gain = selected["gain_ft"]
                    st.caption(f"Distance class: {dist_class}; catalog gain: {'unknown' if pd.isna(gain) else f'{gain:,.0f} ft'}.")
                    gain_ft = st.number_input("Elevation gain (ft)", min_value=0.0,
                                              value=None if pd.isna(gain) else float(gain), step=100.0)
    else:
        race = st.text_input("Race name (optional)") or None
        dist_class = st.selectbox("Distance class", list(TARGETS), index=None)
        distance_km = optional_number("Distance (km)", 1.0, step=0.1)
        gain_ft = optional_number("Elevation gain (ft)", 0.0, step=100.0)

    st.header("Estimated race-day weather")
    st.caption(
        "Weather fields are editable. Selecting a race fills available historical medians. "
        "Changing the race or its date refreshes these values."
    )
    cutoff = min(race_date, date.today()) if race_date is not None else date.today()
    selected_weather_race = race if race_mode == "Look up race" else None
    weather_context = (
        race_mode, selected_weather_race,
        race_date if selected_weather_race else None,
        cutoff if selected_weather_race else None,
    )
    if st.session_state.get("weather_context") != weather_context:
        medians = {field: None for field in WEATHER_FIELDS}
        observed_days = 0
        weather_error = None
        if selected_weather_race:
            try:
                medians, observed_days = historical_weather_medians(
                    load_weather_history(), selected_weather_race, cutoff
                )
            except (OSError, ValueError, KeyError) as exc:
                weather_error = str(exc)
        for field, value in medians.items():
            st.session_state[f"weather_{field}"] = value
        st.session_state["weather_context"] = weather_context
        st.session_state["weather_observed_days"] = observed_days
        st.session_state["weather_error"] = weather_error
    if st.session_state.get("weather_error"):
        st.warning(f"Could not load historical weather: {st.session_state['weather_error']}. Enter estimates manually.")
    elif selected_weather_race:
        observed_days = st.session_state["weather_observed_days"]
        if observed_days:
            st.caption(
                f"Historical medians from {observed_days:,} race day(s) before {cutoff:%Y-%m-%d}; "
                "availability may differ by field."
            )
        else:
            st.info("No usable historical weather before this date for the selected race. Enter estimates manually.")
    columns = st.columns(3)
    with columns[0]:
        high = optional_number("High temperature (°F)", -100.0, 160.0, key="weather_high_f")
        low = optional_number("Low temperature (°F)", -100.0, 160.0, key="weather_low_f")
    with columns[1]:
        humidity = optional_number("Relative humidity (%)", 0.0, 100.0, key="weather_humidity_pct")
        precipitation = optional_number(
            "Precipitation (inches)", 0.0, step=0.1, key="weather_precip_in", format="%.4f"
        )
    with columns[2]:
        wind = optional_number("Maximum wind (mph)", 0.0, key="weather_max_wind_mph")
    if high is not None and low is not None and low > high:
        st.warning("Low temperature is higher than high temperature. Adjust the estimates before predicting.")
    weather = {"high_f": high, "low_f": low, "humidity_pct": humidity,
               "precip_in": precipitation, "max_wind_mph": wind}

    # Construct the same model-ready columns for lookup and manual entry.
    if st.button("Predict finish and finish time", type="primary"):
        try:
            if race_date is None or dist_class is None or distance_km is None:
                raise ValueError("Select a race date, distance class, and distance.")
            if mode == "Look up runner" and participant_id is None:
                raise ValueError("Select a runner, or enter a runner manually.")
            options = dict(race_date=race_date.isoformat(), dist_class=dist_class,
                           distance_km=distance_km, gain_ft=gain_ft, age=age,
                           gender=gender, race=race, weather=weather)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                if mode == "Look up runner":
                    features = runner_profile(participant_id, results, finishers, **options)
                else:
                    features = manual_profile(history=history, **options)
                for warning in caught:
                    st.warning(str(warning.message))
            risk_models, time_model = load_models()
            dnf, band = predict_risk(features, risk_models, race_date)
            hours = float(time_model.predict_for_date(features, race_date)[0])
            st.subheader("Prediction")
            st.metric("Estimated chance of finishing", f"{(1 - dnf) * 100:.1f}%")
            st.metric("Estimated chance of DNF", f"{dnf * 100:.1f}%")
            st.metric(f"Relative DNF risk for {dist_class}", band)
            st.caption(
                "Risk bands compare the estimate with validation-period predictions for the same distance. "
                "Even lower relative risk does not mean low absolute risk. "
                "Recorded DNFs may be incomplete; estimates are not safety advice."
            )
            if hours > 0:
                st.metric("Estimated time if finished", f"{hours:.2f} hours")
            else:
                st.warning("The time model produced a non-positive estimate; no valid finish time can be displayed.")
            st.caption("The finish-time estimate is conditional on finishing.")
        except (ValueError, KeyError, OSError) as exc:
            st.error(f"Cannot make prediction: {exc}")
            st.info("If models are missing or outdated, run the training commands in the app README.")


if __name__ == "__main__":
    main()