"""Compare distance-specific DNF classifiers without changing app artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import build_training_features
from src.models.common import make_pipeline, model_inputs
from src.models.evaluate import evaluate_dnf


MODEL_NAMES = ("logistic_sgd", "random_forest", "gradient_boosting")


def make_model(name):
    """Construct a candidate classifier; the app's DNF trainer reuses this factory."""
    if name == "logistic_sgd":
        estimator = SGDClassifier(loss="log_loss", random_state=42, max_iter=1000, tol=1e-3)
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=30, min_samples_leaf=10, max_features=0.8,
            max_samples=0.4, n_jobs=2, random_state=42,
        )
    elif name == "gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=31, learning_rate=0.1,
            min_samples_leaf=20, early_stopping=False, random_state=42,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    model = make_pipeline(estimator)
    model.set_params(preprocess__sparse_threshold=0)
    return model


def probability_metrics(actual, probabilities):
    actual = np.asarray(actual)
    probabilities = np.asarray(probabilities, dtype=float)
    metrics = evaluate_dnf(actual, probabilities)
    metrics["recorded_dnfs"] = int(np.sum(actual == 1))
    metrics["mean_predicted_dnf_probability"] = float(np.mean(probabilities))
    metrics["average_precision"] = (
        float(average_precision_score(actual, probabilities))
        if np.unique(actual).size == 2 else None
    )
    metrics["roc_auc"] = metrics.get("roc_auc")
    metrics["threshold"] = 0.5
    return metrics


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
        "selection_metric": "lowest validation Brier score, separately for each distance",
        "distances": {},
    }
    pooled_train = frame.loc[frame["race_day"] < validation_start]
    pooled_refit = frame.loc[frame["race_day"] < test_start]
    if pooled_train["dnf"].nunique() != 2 or pooled_refit["dnf"].nunique() != 2:
        raise ValueError("Pooled training periods must contain both outcomes.")
    if progress:
        progress("All distances: fitting pooled logistic references")
    pooled_validation = make_model("logistic_sgd")
    pooled_validation.fit(model_inputs(pooled_train), pooled_train["dnf"])
    pooled_test = make_model("logistic_sgd")
    pooled_test.fit(model_inputs(pooled_refit), pooled_refit["dnf"])

    for distance in TARGETS:
        rows = frame.loc[frame["dist_class"] == distance]
        train = rows.loc[rows["race_day"] < validation_start]
        validation = rows.loc[(rows["race_day"] >= validation_start) & (rows["race_day"] < test_start)]
        test = rows.loc[rows["race_day"] >= test_start]
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"{distance} must have training, validation, and test rows.")
        if train["dnf"].nunique() != 2:
            raise ValueError(f"{distance} training must contain both DNF and non-DNF outcomes.")
        validation_inputs = model_inputs(validation)
        validation_results = {}
        for name in model_names:
            if progress:
                progress(f"{distance}: fitting {name} for validation")
            model = make_model(name)
            model.fit(model_inputs(train), train["dnf"])
            validation_results[name] = probability_metrics(
                validation["dnf"], model.predict_proba(validation_inputs)[:, 1]
            )
        winner = min(model_names, key=lambda name: validation_results[name]["brier"])
        refit = pd.concat([train, validation])
        if progress:
            progress(f"{distance}: refitting selected model {winner} for test")
        model = make_model(winner)
        model.fit(model_inputs(refit), refit["dnf"])
        test_inputs = model_inputs(test)
        report["distances"][distance] = {
            "training_rows": len(train),
            "training_dnf_rate": float(train["dnf"].mean()),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "validation_models": validation_results,
            "validation_pooled_logistic": probability_metrics(
                validation["dnf"], pooled_validation.predict_proba(validation_inputs)[:, 1]
            ),
            "validation_constant_baseline": probability_metrics(
                validation["dnf"], np.full(len(validation), train["dnf"].mean())
            ),
            "selected_model": winner,
            "test_selected_model": probability_metrics(
                test["dnf"], model.predict_proba(test_inputs)[:, 1]
            ),
            "test_pooled_logistic": probability_metrics(
                test["dnf"], pooled_test.predict_proba(test_inputs)[:, 1]
            ),
            "test_constant_baseline": probability_metrics(
                test["dnf"], np.full(len(test), refit["dnf"].mean())
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-start", default="2023-01-01")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--output", default="artifacts/dnf_comparison.json")
    args = parser.parse_args()
    results, finishers, dnf = load_and_clean()
    print("Building historical features...", flush=True)
    features = build_training_features(dnf, results, finishers, load_weather())
    report = compare(features, args.validation_start, args.test_start,
                     progress=lambda message: print(message, flush=True))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
