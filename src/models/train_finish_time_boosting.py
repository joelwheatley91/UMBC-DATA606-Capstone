"""Train distance-specific gradient-boosting finish-time models."""

import argparse
import json

from src.data.clean_data import TARGETS, load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import build_training_features
from src.models.common import chronological_split, model_inputs, save_model
from src.models.compare_finish_time import make_model, subgroup_metrics, thresholds_for
from src.models.distance_finish_time import DistanceFinishTimeModel


def train(frame, cutoff, progress=None):
    """Fit one finish-time regressor per distance and evaluate on later finishers."""
    train_rows, test_rows = chronological_split(frame, cutoff)
    models = {}
    metrics = {}
    for distance in TARGETS:
        training = train_rows.loc[train_rows["dist_class"] == distance]
        testing = test_rows.loc[test_rows["dist_class"] == distance]
        if training.empty or testing.empty:
            raise ValueError(f"{distance} must have training and test rows.")
        if progress:
            progress(f"{distance}: training gradient boosting")
        model = make_model("gradient_boosting")
        model.fit(model_inputs(training), training["time_hr"])
        models[distance] = model
        predictions = model.predict(model_inputs(testing))
        # Subgroup thresholds come from training, not the later test period.
        metrics[distance] = {
            "training_rows": len(training),
            "test": subgroup_metrics(testing["time_hr"], predictions, thresholds_for(training)),
        }
    return DistanceFinishTimeModel(models, cutoff), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", default="2024-01-01", help="First test date (YYYY-MM-DD)")
    parser.add_argument("--output", default="artifacts/finish_time_boosting_history.joblib")
    args = parser.parse_args()
    results, finishers, _ = load_and_clean()
    print("Building historical features...", flush=True)
    features = build_training_features(finishers, results, finishers, load_weather())
    print(f"Excluded {features['race_day'].isna().sum():,} rows with unparsed dates.", flush=True)
    model, metrics = train(features, args.cutoff, progress=lambda message: print(message, flush=True))
    # Save the distance router and its fitted pipelines, not the held-out rows.
    save_model(model, args.output, "finish_time", args.cutoff)
    print(json.dumps(metrics, indent=2))
    print(f"Saved training-period models to {args.output}")


if __name__ == "__main__":
    main()
