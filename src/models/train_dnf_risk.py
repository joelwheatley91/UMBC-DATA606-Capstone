"""Train, calibrate, and evaluate experimental distance-relative DNF risk bands."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import MODEL_FEATURES, build_training_features
from src.models.common import model_inputs
from src.models.compare_dnf import make_model
from src.prediction.dnf_risk import RISK_LABELS, calibrated_probabilities, probability_logits, risk_band


# Model families were selected in earlier distance-specific comparisons.
SELECTED_MODELS = {
    "50K": "gradient_boosting",
    "50 Mile": "gradient_boosting",
    "100K": "random_forest",
    "100 Mile": "gradient_boosting",
}


def evaluate_bands(actual, probabilities, boundaries):
    """Compare mean predicted risk with observed DNF rates within each band."""
    actual = np.asarray(actual, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.array([risk_band(p, boundaries) for p in probabilities])
    bands = {}
    for label in RISK_LABELS:
        mask = labels == label
        bands[label] = {
            "rows": int(mask.sum()),
            "recorded_dnfs": int(actual[mask].sum()),
            "mean_predicted_probability": float(probabilities[mask].mean()) if mask.any() else None,
            "recorded_dnf_rate": float(actual[mask].mean()) if mask.any() else None,
        }
    return bands


def train_and_evaluate(frame, calibration_start="2022-01-01",
                       validation_start="2023-01-01", test_start="2024-01-01",
                       model_names=None, progress=None):
    """Train on earlier races, calibrate, set bands, and evaluate on later races."""
    dates = [pd.Timestamp(date) for date in (calibration_start, validation_start, test_start)]
    if any(pd.isna(day) for day in dates) or not dates[0] < dates[1] < dates[2]:
        raise ValueError("Calibration, validation, and test start dates must be strictly increasing.")
    if model_names is None:
        model_names = SELECTED_MODELS
    if set(model_names) != set(TARGETS):
        raise ValueError("Exactly one model is required for each distance.")
    bundle = {
        "task": "dnf_risk",
        "features": MODEL_FEATURES,
        "valid_from": str(dates[2].date()),
        "distances": {},
    }
    report = {
        "calibration_start": str(dates[0].date()),
        "validation_start": str(dates[1].date()),
        "test_start": str(dates[2].date()),
        "excluded_unparsed_dates": int(frame["race_day"].isna().sum()),
        "distances": {},
    }
    for distance in TARGETS:
        rows = frame.loc[frame["dist_class"] == distance]
        train = rows.loc[rows["race_day"] < dates[0]]
        calibration = rows.loc[(rows["race_day"] >= dates[0]) & (rows["race_day"] < dates[1])]
        validation = rows.loc[(rows["race_day"] >= dates[1]) & (rows["race_day"] < dates[2])]
        test = rows.loc[rows["race_day"] >= dates[2]]
        if any(part.empty for part in (train, calibration, validation, test)):
            raise ValueError(f"{distance} needs nonempty training, calibration, validation, and test periods.")
        if train["dnf"].nunique() != 2 or calibration["dnf"].nunique() != 2:
            raise ValueError(f"{distance} training and calibration periods must contain both outcomes.")
        if progress:
            progress(f"{distance}: training {model_names[distance]} and calibrating")
        # Train the classifier first; use a separate later year to calibrate its logits.
        model = make_model(model_names[distance])
        model.fit(model_inputs(train), train["dnf"])
        calibration_raw = model.predict_proba(model_inputs(calibration))[:, 1]
        calibrator = LogisticRegression(C=1e6, random_state=42, max_iter=1000)
        calibrator.fit(probability_logits(calibration_raw), calibration["dnf"])
        if calibrator.coef_[0, 0] <= 0:
            raise ValueError(f"{distance} calibration does not preserve risk ordering.")
        # Quartiles define relative risk bands; test outcomes do not choose boundaries.
        val_probability = calibrated_probabilities(model, calibrator, validation)
        boundaries = np.quantile(val_probability, [0.25, 0.5, 0.75]).tolist()
        risk_band(0.5, boundaries)
        test_raw = model.predict_proba(model_inputs(test))[:, 1]
        test_probability = calibrated_probabilities(model, calibrator, test)
        bundle["distances"][distance] = {
            "model_name": model_names[distance],
            "model": model,
            "calibrator": calibrator,
            "boundaries": boundaries,
        }
        report["distances"][distance] = {
            "model_name": model_names[distance],
            "training_rows": len(train),
            "calibration_rows": len(calibration),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "band_boundaries": boundaries,
            "validation_bands": evaluate_bands(validation["dnf"], val_probability, boundaries),
            "test_raw_brier": float(brier_score_loss(test["dnf"], test_raw)),
            "test_calibrated_brier": float(brier_score_loss(test["dnf"], test_probability)),
            "test_bands": evaluate_bands(test["dnf"], test_probability, boundaries),
        }
    return bundle, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-start", default="2022-01-01")
    parser.add_argument("--validation-start", default="2023-01-01")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--output", default="artifacts/dnf_risk_history.joblib")
    parser.add_argument("--report", default="artifacts/dnf_risk_history_evaluation.json")
    args = parser.parse_args()
    output = Path(args.output)
    report_path = Path(args.report)
    if output.resolve() == report_path.resolve():
        raise ValueError("Model artifact and evaluation report must have different paths.")
    results, finishers, dnf = load_and_clean()
    print("Building historical features...", flush=True)
    features = build_training_features(dnf, results, finishers, load_weather())
    bundle, report = train_and_evaluate(
        features, args.calibration_start, args.validation_start, args.test_start,
        progress=lambda message: print(message, flush=True),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved risk artifact to {output} and evaluation to {report_path}")


if __name__ == "__main__":
    main()
