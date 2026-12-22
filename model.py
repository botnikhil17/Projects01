"""Train and evaluate a startup-profit regression pipeline."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
NUMERIC = ["R&D Spend", "Administration", "Marketing Spend"]
FEATURES = NUMERIC + ["State"]
TARGET = "Profit"
DEFAULT_MODEL = ROOT / "artifacts" / "startup_profit.joblib"


def make_pipeline():
    preprocess = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC),
        ("state", OneHotEncoder(handle_unknown="ignore"), ["State"]),
    ])
    return Pipeline([("preprocess", preprocess), ("regression", LinearRegression())])


def train(data_path, output_path=DEFAULT_MODEL):
    frame = pd.read_csv(data_path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(frame) < 10:
        raise ValueError("At least 10 observations are required for a train/test split.")
    frame = frame[FEATURES + [TARGET]].copy()
    for column in NUMERIC + [TARGET]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame.isna().any().any() or not np.isfinite(frame[NUMERIC + [TARGET]].to_numpy()).all():
        raise ValueError("Dataset contains missing or non-finite values.")
    if (frame[NUMERIC] < 0).any().any():
        raise ValueError("Spending inputs must be non-negative.")
    X, y = frame[FEATURES], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "test_rows": len(y_test),
    }
    # Refit on the full dataset only after the holdout evaluation.
    pipeline.fit(X, y)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "50_Startups.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    for key, value in train(args.data, args.output).items():
        print(f"{key}: {value}")
