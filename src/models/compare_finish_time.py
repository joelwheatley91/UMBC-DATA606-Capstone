"""Compare finish-time models by distance without changing app artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.svm import LinearSVR

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import NUMERIC_FEATURES, build_training_features
from src.models.common import make_pipeline, model_inputs
from src.models.evaluate import evaluate_finish_time


MODEL_NAMES = (
    "ridge", "enhanced_ridge", "elastic_net", "linear_svr",
    "random_forest", "gradient_boosting", "xgboost",
)
EXTRA_FEATURES = ("same_distance_expected_hours", "last_pace_expected_hours")


def inputs(frame, enhanced=False):
    features = model_inputs(frame)
    if enhanced:
        features["same_distance_expected_hours"] = (
            features["same_distance_mean_pace"] * features["distance_mi"] / 60
        )
        features["last_pace_expected_hours"] = (
            features["prior_last_pace"] * features["distance_mi"] / 60
        )
    return features


def make_model(name):
    """Construct a candidate regressor; the app trainer uses gradient_boosting."""
    if name in ("ridge", "enhanced_ridge"):
        estimator = Ridge(alpha=1.0)
    elif name == "elastic_net":
        estimator = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000, random_state=42)
    elif name == "linear_svr":
        estimator = LinearSVR(C=1.0, epsilon=0.1, max_iter=5000, random_state=42)
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=30, min_samples_leaf=10, max_features=0.8,
            max_samples=0.4, n_jobs=2, random_state=42,
        )
    elif name == "gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=31, learning_rate=0.1,
            min_samples_leaf=20, early_stopping=False, random_state=42,
        )
    elif name == "xgboost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            objective="reg:squarederror", tree_method="hist",
            n_jobs=2, random_state=42,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    pipeline = make_pipeline(estimator)
    pipeline.set_params(preprocess__sparse_threshold=0)
    if name == "enhanced_ridge":
        preprocessor = pipeline.named_steps["preprocess"]
        preprocessor.transformers[0] = (
            "numeric", preprocessor.transformers[0][1],
            NUMERIC_FEATURES + list(EXTRA_FEATURES),
        )
    return pipeline


def subgroup_metrics(actual, predicted, thresholds):
    """Evaluate overall errors and finishers faster than training-derived thresholds."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    result = evaluate_finish_time(actual, predicted)
    result["mean_signed_error_hours"] = float(np.mean(predicted - actual))
    for label, threshold in thresholds.items():
        mask = actual <= threshold
        result[label] = {
            "training_time_threshold_hours": float(threshold),
            "rows": int(mask.sum()),
            "metrics": evaluate_finish_time(actual[mask], predicted[mask]) if mask.any() else None,
            "mean_signed_error_hours": float(np.mean(predicted[mask] - actual[mask])) if mask.any() else None,
        }
    return result


def thresholds_for(train):
    """Calculate fast-finisher cutoffs using training times rather than test outcomes."""
    return {
        "fastest_1_percent": float(train["time_hr"].quantile(0.01)),
        "fastest_5_percent": float(train["time_hr"].quantile(0.05)),
    }


def compare(frame, validation_start, test_start, model_names=MODEL_NAMES, progress=None):
    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)
    if pd.isna(validation_start) or pd.isna(test_start) or validation_start >= test_start:
        raise ValueError("Validation start must be earlier than test start.")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("Provide at least one distinct model.")
    unknown = set(model_names) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(sorted(unknown))}")

    report = {
        "validation_start": str(validation_start.date()),
        "test_start": str(test_start.date()),
        "excluded_unparsed_dates": int(frame["race_day"].isna().sum()),
        "selection_metric": "validation mape_percent, separately for each distance",
        "distances": {},
    }
    pooled_train = frame.loc[frame["race_day"] < validation_start]
    pooled_refit = frame.loc[frame["race_day"] < test_start]
    if pooled_train.empty or pooled_refit.empty:
        raise ValueError("Pooled comparison needs training rows.")
    if progress:
        progress("All distances: fitting pooled Ridge references")
    pooled_validation_model = make_model("ridge")
    pooled_validation_model.fit(inputs(pooled_train), pooled_train["time_hr"])
    pooled_test_model = make_model("ridge")
    pooled_test_model.fit(inputs(pooled_refit), pooled_refit["time_hr"])

    for distance in TARGETS:
        rows = frame.loc[frame["dist_class"] == distance]
        train = rows.loc[rows["race_day"] < validation_start]
        validation = rows.loc[(rows["race_day"] >= validation_start) & (rows["race_day"] < test_start)]
        test = rows.loc[rows["race_day"] >= test_start]
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"{distance} must have training, validation, and test rows.")
        thresholds = thresholds_for(train)
        validation_results = {}
        for name in model_names:
            if progress:
                progress(f"{distance}: fitting {name} for validation")
            model = make_model(name)
            enhanced = name == "enhanced_ridge"
            model.fit(inputs(train, enhanced), train["time_hr"])
            predictions = model.predict(inputs(validation, enhanced))
            validation_results[name] = subgroup_metrics(validation["time_hr"], predictions, thresholds)

        winner = min(model_names, key=lambda name: validation_results[name]["mape_percent"])
        refit = pd.concat([train, validation])
        if progress:
            progress(f"{distance}: refitting selected model {winner} for test")
        model = make_model(winner)
        enhanced = winner == "enhanced_ridge"
        model.fit(inputs(refit, enhanced), refit["time_hr"])
        prediction = model.predict(inputs(test, enhanced))
        test_thresholds = thresholds_for(refit)
        baseline_prediction = np.full(len(test), refit["time_hr"].median())
        report["distances"][distance] = {
            "training_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "validation_models": validation_results,
            "validation_pooled_ridge": subgroup_metrics(
                validation["time_hr"], pooled_validation_model.predict(inputs(validation)), thresholds
            ),
            "selected_model": winner,
            "test_selected_model": subgroup_metrics(test["time_hr"], prediction, test_thresholds),
            "test_pooled_ridge": subgroup_metrics(
                test["time_hr"], pooled_test_model.predict(inputs(test)), test_thresholds
            ),
            "test_median_baseline": subgroup_metrics(test["time_hr"], baseline_prediction, test_thresholds),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-start", default="2023-01-01")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--output", default="artifacts/finish_time_comparison.json")
    args = parser.parse_args()
    results, finishers, _ = load_and_clean()
    print("Building historical features...", flush=True)
    features = build_training_features(finishers, results, finishers, load_weather())
    report = compare(features, args.validation_start, args.test_start,
                     progress=lambda message: print(message, flush=True))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
