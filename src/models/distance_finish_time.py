"""Distance routing for finish-time models."""

import numpy as np
import pandas as pd

from src.data.clean_data import TARGETS
from src.models.common import model_inputs


class DistanceFinishTimeModel:
    """Route each row to the model for its distance while retaining row order."""

    def __init__(self, models, cutoff):
        if set(models) != set(TARGETS):
            raise ValueError("A finish-time model is required for each distance.")
        self.models = models
        self.cutoff = str(pd.Timestamp(cutoff).date())

    def predict(self, features):
        """Predict each distance separately, preserving the original row order."""
        inputs = model_inputs(features)
        distances = inputs["dist_class"]
        if distances.isna().any() or not distances.isin(self.models).all():
            raise ValueError("Each row must have a supported finish-time distance.")
        predictions = np.empty(len(inputs), dtype=float)
        for distance, model in self.models.items():
            positions = np.flatnonzero(distances.eq(distance).to_numpy())
            if len(positions):
                predictions[positions] = model.predict(inputs.iloc[positions])
        return predictions

    def predict_for_date(self, features, race_date):
        """Reject dates before the model's training cutoff to avoid future leakage."""
        day = pd.to_datetime(race_date, errors="raise")
        if pd.isna(day) or day < pd.Timestamp(self.cutoff):
            raise ValueError(
                f"Finish-time estimates require a race date on or after {self.cutoff}; "
                "earlier predictions would use future training information."
            )
        return self.predict(features)
