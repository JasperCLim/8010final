"""Train and save the first SweetSpot-based energy prediction model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features.engineer_features import (
    CATEGORICAL_FEATURES,
    DEFAULT_OUTPUT_PATH,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_feature_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "model" / "energy_predictor"
MODEL_PATH = MODEL_DIRECTORY / "random_forest.joblib"
METADATA_PATH = MODEL_DIRECTORY / "metadata.json"


def train_model(features: pd.DataFrame) -> Pipeline:
    """Fit a random-forest regressor on the supplied engineered dataset."""
    feature_columns = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    if features.empty:
        raise ValueError("Cannot train the energy model on an empty dataset")
    missing_columns = sorted(
        set([*feature_columns, TARGET_COLUMN]) - set(features.columns)
    )
    if missing_columns:
        raise ValueError(f"Training features are missing columns: {missing_columns}")

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("model", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(features[feature_columns], features[TARGET_COLUMN])
    return pipeline


def main() -> None:
    features = (
        pd.read_csv(DEFAULT_OUTPUT_PATH)
        if DEFAULT_OUTPUT_PATH.is_file()
        else build_feature_frame()
    )
    pipeline = train_model(features)

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    metadata = {
        "model_type": "RandomForestRegressor",
        "target": TARGET_COLUMN,
        "target_unit": "kWh per measured workload",
        "input_features": [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES],
        "training_rows": int(len(features)),
        "model_count": int(features["model"].nunique()),
        "random_state": 42,
        "scikit_learn_version": sklearn.__version__,
        "evaluation_performed": False,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        f"Trained on {len(features)} workload rows from "
        f"{features['model'].nunique()} models. Model: {MODEL_PATH}"
    )


if __name__ == "__main__":
    main()
