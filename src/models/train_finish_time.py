"""Train a simple finish-time regressor. Run with python -m src.models.train_finish_time."""

import argparse
import json

from sklearn.linear_model import Ridge

from src.data.clean_data import load_and_clean
from src.data.load_data import load_weather
from src.features.build_features import build_training_features
from src.models.common import chronological_split, make_pipeline, model_inputs, save_model
from src.models.evaluate import evaluate_finish_time


def train(frame, cutoff):
    train_rows, test_rows = chronological_split(frame, cutoff)
    model = make_pipeline(Ridge(alpha=1.0))
    model.fit(model_inputs(train_rows), train_rows["time_hr"])
    predictions = model.predict(model_inputs(test_rows))
    metrics = evaluate_finish_time(test_rows["time_hr"], predictions)
    metrics["median_baseline"] = evaluate_finish_time(
        test_rows["time_hr"], [train_rows["time_hr"].median()] * len(test_rows)
    )
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", default="2024-01-01", help="First test date (YYYY-MM-DD)")
    parser.add_argument("--output", default="artifacts/finish_time_weather.joblib")
    args = parser.parse_args()
    results, finishers, _ = load_and_clean()
    features = build_training_features(finishers, results, finishers, load_weather())
    print(f"Excluded {features['race_day'].isna().sum():,} rows with unparsed dates.")
    model, metrics = train(features, args.cutoff)
    save_model(model, args.output, "finish_time", args.cutoff)
    print(json.dumps(metrics, indent=2))
    print(f"Saved training-period model to {args.output}")


if __name__ == "__main__":
    main()