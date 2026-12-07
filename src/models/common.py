"""Shared baseline training setup."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build_features import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES


def model_inputs(frame):
    """Return a consistent feature schema for training and prediction."""
    missing = set(MODEL_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model features: {', '.join(sorted(missing))}")
    result = frame[MODEL_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
    return result


def make_pipeline(estimator):
    """Build shared imputation, scaling, encoding, and estimator steps."""
    # The fitted pipeline learns imputation and scaling from training rows only.
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def chronological_split(frame, cutoff):
    """Split at a date; exclude rows with unknown race dates."""
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff):
        raise ValueError("A valid cutoff date is required")
    valid = frame.loc[frame["race_day"].notna()]
    train = valid.loc[valid["race_day"] < cutoff]
    test = valid.loc[valid["race_day"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Both training and test periods must contain rows; choose another cutoff.")
    return train, test


def save_model(model, path, task, cutoff):
    """Save the trained model with its task, feature schema, and date cutoff."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "task": task, "features": MODEL_FEATURES, "cutoff": str(cutoff)}, path)
