"""Compare boosting models and evaluate split-conformal finish-time ranges."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import build_training_features
from src.models.common import model_inputs
from src.models.compare_finish_time import make_model, subgroup_metrics, thresholds_for


MODEL_NAMES = ("sklearn_boosting", "xgboost")


def build_model(name):
    if name == "sklearn_boosting":
        return make_model("gradient_boosting")
    if name == "xgboost":
        return make_model("xgboost")
    raise ValueError(f"Unknown model: {name}")


def conformal_radius(actual, predicted, coverage):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Coverage must be strictly between 0 and 1.")
    if actual.ndim != 1 or predicted.shape != actual.shape or not len(actual):
        raise ValueError("Calibration actuals and predictions must be nonempty matching vectors.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Calibration actuals and predictions must be finite.")
    rank = math.ceil((len(actual) + 1) * coverage)
    if rank > len(actual):
        raise ValueError("Calibration period has too few rows for the requested coverage.")
    return float(np.partition(np.abs(actual - predicted), rank - 1)[rank - 1])


def interval_metrics(actual, predicted, radius, thresholds):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (actual.ndim != 1 or actual.shape != predicted.shape or not len(actual)
            or not np.isfinite(actual).all() or not np.isfinite(predicted).all()
            or not np.isfinite(radius) or radius < 0):
        raise ValueError("Interval inputs must be matching, nonempty finite vectors and a nonnegative radius.")
    lower, upper = predicted - radius, predicted + radius
    covered = (lower <= actual) & (actual <= upper)
    result = {
        "rows": len(actual),
        "coverage": float(covered.mean()),
        "mean_width_hours": float((upper - lower).mean()),
        "below_interval_fraction": float((actual < lower).mean()),
        "above_interval_fraction": float((actual > upper).mean()),
        "nonpositive_lower_fraction": float((lower <= 0).mean()),
    }
    for label, threshold in thresholds.items():
        selected = actual <= threshold
        result[label] = {
            "rows": int(selected.sum()),
            "coverage": float(covered[selected].mean()) if selected.any() else None,
            "below_interval_fraction": float((actual[selected] < lower[selected]).mean()) if selected.any() else None,
            "above_interval_fraction": float((actual[selected] > upper[selected]).mean()) if selected.any() else None,
        }
    return result


def experiment(frame, calibration_start="2023-01-01", test_start="2024-01-01",
               coverage=0.8, model_names=MODEL_NAMES, progress=None):
    calibration_start, test_start = pd.Timestamp(calibration_start), pd.Timestamp(test_start)
    if pd.isna(calibration_start) or pd.isna(test_start) or calibration_start >= test_start:
        raise ValueError("Calibration start must be earlier than test start.")
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Coverage must be strictly between 0 and 1.")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("Provide at least one distinct model.")
    unknown = set(model_names) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(sorted(unknown))}")
    report = {
        "calibration_start": str(calibration_start.date()),
        "test_start": str(test_start.date()),
        "target_coverage": float(coverage),
        "excluded_unparsed_dates": int(frame["race_day"].isna().sum()),
        "distances": {},
    }
    for distance in TARGETS:
        rows = frame.loc[frame["dist_class"] == distance]
        train = rows.loc[rows["race_day"] < calibration_start]
        calibration = rows.loc[(rows["race_day"] >= calibration_start) & (rows["race_day"] < test_start)]
        test = rows.loc[rows["race_day"] >= test_start]
        if train.empty or calibration.empty or test.empty:
            raise ValueError(f"{distance} needs nonempty training, calibration, and test periods.")
        thresholds = thresholds_for(train)
        distance_report = {
            "training_rows": len(train), "calibration_rows": len(calibration),
            "test_rows": len(test), "models": {},
        }
        for name in model_names:
            if progress:
                progress(f"{distance}: training {name}")
            model = build_model(name)
            model.fit(model_inputs(train), train["time_hr"])
            calibration_predictions = model.predict(model_inputs(calibration))
            radius = conformal_radius(calibration["time_hr"], calibration_predictions, coverage)
            test_predictions = model.predict(model_inputs(test))
            distance_report["models"][name] = {
                "calibration_radius_hours": radius,
                "test_point": subgroup_metrics(test["time_hr"], test_predictions, thresholds),
                "test_interval": interval_metrics(test["time_hr"], test_predictions, radius, thresholds),
            }
        report["distances"][distance] = distance_report
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-start", default="2023-01-01")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--output", default="artifacts/finish_time_range_experiment.json")
    args = parser.parse_args()
    results, finishers, _ = load_and_clean()
    print("Building historical features...", flush=True)
    features = build_training_features(finishers, results, finishers, load_weather())
    report = experiment(features, args.calibration_start, args.test_start, args.coverage,
                        progress=lambda message: print(message, flush=True))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved experiment to {output}")


if __name__ == "__main__":
    main()
