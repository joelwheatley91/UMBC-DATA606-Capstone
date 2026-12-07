"""Compare finish-time models with the most recent same-distance finish."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import _prior_join, add_race_day, build_training_features
from src.models.common import model_inputs
from src.models.compare_finish_time import inputs, make_model, subgroup_metrics, thresholds_for
from src.models.experiment_finish_time_ranges import build_model


MODEL_NAMES = ("ridge", "enhanced_ridge", "random_forest", "gradient_boosting", "xgboost")


def add_previous_time(rows, finishers):
    """Use the last strictly earlier date's median same-distance qualifying time."""
    history = add_race_day(finishers).dropna(subset=["participant_id", "dist_class", "race_day", "time_hr"])
    for key in ("participant_id", "dist_class"):
        history[key] = history[key].astype(rows[key].dtype)
    daily = (history.groupby(["participant_id", "dist_class", "race_day"], observed=True)
             .agg(previous_time_hours=("time_hr", "median")).reset_index())
    return _prior_join(rows, daily, ["participant_id", "dist_class"], ["previous_time_hours"])


def compare(frame, training_cutoff="2023-01-01", test_start="2024-01-01",
            model_names=MODEL_NAMES, progress=None):
    cutoff, test_start = pd.Timestamp(training_cutoff), pd.Timestamp(test_start)
    if pd.isna(cutoff) or pd.isna(test_start) or cutoff > test_start:
        raise ValueError("Training cutoff must be on or before test start.")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("Provide at least one distinct model.")
    unknown = set(model_names) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(sorted(unknown))}")
    training = frame.loc[frame["race_day"] < cutoff]
    if training.empty:
        raise ValueError("Training period has no rows.")
    if progress:
        progress("All distances: fitting pooled Ridge reference")
    pooled = make_model("ridge")
    pooled.fit(model_inputs(training), training["time_hr"])
    report = {
        "training_cutoff": str(cutoff.date()),
        "test_start": str(test_start.date()),
        "excluded_unparsed_dates": int(frame["race_day"].isna().sum()),
        "distances": {},
    }
    for distance in TARGETS:
        train = training.loc[training["dist_class"] == distance]
        test = frame.loc[(frame["race_day"] >= test_start) & (frame["dist_class"] == distance)]
        if train.empty or test.empty:
            raise ValueError(f"{distance} needs nonempty training and test periods.")
        eligible = test.loc[test["previous_time_hours"].notna()]
        thresholds = thresholds_for(train)
        result = {
            "training_rows": len(train),
            "test_rows": len(test),
            "eligible_rows": len(eligible),
            "eligible_fraction": len(eligible) / len(test),
            "fastest_1_percent_training_threshold_hours": thresholds["fastest_1_percent"],
            "fastest_5_percent_training_threshold_hours": thresholds["fastest_5_percent"],
            "models": {},
        }
        if not eligible.empty:
            result["models"]["previous_time"] = subgroup_metrics(
                eligible["time_hr"], eligible["previous_time_hours"], thresholds
            )
            result["models"]["pooled_ridge"] = subgroup_metrics(
                eligible["time_hr"], pooled.predict(model_inputs(eligible)), thresholds
            )
            for name in model_names:
                if progress:
                    progress(f"{distance}: fitting {name}")
                model = build_model("xgboost") if name == "xgboost" else make_model(name)
                enhanced = name == "enhanced_ridge"
                model.fit(inputs(train, enhanced), train["time_hr"])
                result["models"][name] = subgroup_metrics(
                    eligible["time_hr"], model.predict(inputs(eligible, enhanced)), thresholds
                )
        report["distances"][distance] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-cutoff", default="2023-01-01")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--output", default="artifacts/previous_time_comparison.json")
    args = parser.parse_args()
    results, finishers, _ = load_and_clean()
    print("Building historical features...", flush=True)
    features = build_training_features(finishers, results, finishers, load_weather())
    features = add_previous_time(features, finishers)
    report = compare(features, args.training_cutoff, args.test_start,
                     progress=lambda message: print(message, flush=True))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
