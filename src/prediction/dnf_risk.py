"""Load and apply distance-relative DNF risk models."""

import joblib
import numpy as np
import pandas as pd

from src.data.clean_data import TARGETS
from src.features.build_features import MODEL_FEATURES
from src.models.common import model_inputs


RISK_LABELS = ("Lower", "Moderate", "Higher", "Highest")


def probability_logits(probabilities):
    """Convert probabilities to finite log-odds for the fitted calibrator."""
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("DNF probabilities must be finite values between 0 and 1.")
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def calibrated_probabilities(model, calibrator, frame):
    """Apply the classifier and then its separate probability calibration."""
    raw = model.predict_proba(model_inputs(frame))[:, 1]
    return calibrator.predict_proba(probability_logits(raw))[:, 1]


def risk_band(probability, boundaries):
    """Assign a distance-relative risk band from three ordered cutoffs."""
    value = np.asarray([probability], dtype=float)
    probability_logits(value)
    cutoffs = np.asarray(boundaries, dtype=float)
    if (cutoffs.shape != (3,) or not np.isfinite(cutoffs).all()
            or (cutoffs < 0).any() or (cutoffs > 1).any()
            or not np.all(np.diff(cutoffs) > 0)):
        raise ValueError("Risk-band boundaries must be three strictly increasing probabilities.")
    return RISK_LABELS[int(np.searchsorted(cutoffs, probability, side="right"))]


def load_risk_models(path):
    """Load only trusted artifacts; joblib deserialization can execute code."""
    bundle = joblib.load(path)
    if bundle.get("task") != "dnf_risk" or bundle.get("features") != MODEL_FEATURES:
        raise ValueError("DNF risk artifact is incompatible with the current feature schema.")
    if set(bundle.get("distances", {})) != set(TARGETS):
        raise ValueError("DNF risk artifact must contain all four distance models.")
    if pd.isna(pd.to_datetime(bundle.get("valid_from"), errors="coerce")):
        raise ValueError("DNF risk artifact must include its first valid prediction date.")
    for distance in TARGETS:
        entry = bundle["distances"][distance]
        if not hasattr(entry.get("model"), "predict_proba") or not hasattr(entry.get("calibrator"), "predict_proba"):
            raise ValueError(f"{distance} risk model or calibrator is missing.")
        risk_band(0.5, entry["boundaries"])
    return bundle


def predict_risk(features, bundle, race_date):
    """Use the distance-specific model and reject dates before its valid period."""
    day = pd.to_datetime(race_date, errors="raise")
    if pd.isna(day) or day < pd.Timestamp(bundle["valid_from"]):
        raise ValueError(
            f"Risk estimates require a race date on or after {bundle['valid_from']}; "
            "earlier predictions would use future information."
        )
    if len(features) != 1:
        raise ValueError("Risk prediction requires exactly one runner profile.")
    distance = features["dist_class"].iloc[0]
    if distance not in bundle["distances"]:
        raise ValueError(f"No DNF risk model for distance {distance!r}.")
    entry = bundle["distances"][distance]
    probability = float(calibrated_probabilities(entry["model"], entry["calibrator"], features)[0])
    return probability, risk_band(probability, entry["boundaries"])
