import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.features.engineer_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_feature_frame,
)
from src.prediction.train_energy_model import train_model


class FeatureEngineeringTests(unittest.TestCase):
    def test_builds_features_and_converts_energy_to_kwh(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_directory = Path(temporary_directory) / "sample-model"
            model_directory.mkdir()
            pd.DataFrame(
                {
                    "Input Length": [100],
                    "Output Length": [50],
                    "Max Batch Size": [8],
                    "Number of requests": [10],
                    "Max Runtime Tokens": [2048],
                    "Energy (KJ)": [3600],
                }
            ).to_csv(model_directory / "sample-model.csv", index=False)

            features = build_feature_frame(Path(temporary_directory))

        row = features.iloc[0]
        self.assertEqual(row["model"], "sample-model")
        self.assertEqual(row["tokens_per_request"], 150)
        self.assertEqual(row["output_input_ratio"], 0.5)
        self.assertEqual(row["total_workload_tokens"], 1500)
        self.assertEqual(row[TARGET_COLUMN], 1.0)

    def test_trains_on_engineered_features(self) -> None:
        rows = []
        for model in ("sample-a", "sample-b"):
            for input_tokens, energy_kwh in ((100, 1.0), (200, 2.0)):
                rows.append(
                    {
                        "model": model,
                        "input_tokens": input_tokens,
                        "output_tokens": 50,
                        "batch_size": 8,
                        "request_count": 10,
                        "max_runtime_tokens": 2048,
                        "tokens_per_request": input_tokens + 50,
                        "output_input_ratio": 50 / input_tokens,
                        "total_workload_tokens": (input_tokens + 50) * 10,
                        "energy_kj": energy_kwh * 3600,
                        TARGET_COLUMN: energy_kwh,
                    }
                )
        features = pd.DataFrame(rows)

        model = train_model(features)
        prediction = model.predict(
            features[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]]
        )

        self.assertEqual(len(prediction), len(features))
        self.assertTrue(all(value >= 0 for value in prediction))

    def test_rejects_missing_required_source_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_directory = Path(temporary_directory) / "sample-model"
            model_directory.mkdir()
            pd.DataFrame({"Input Length": [100]}).to_csv(
                model_directory / "sample-model.csv", index=False
            )

            with self.assertRaisesRegex(ValueError, "missing required columns"):
                build_feature_frame(Path(temporary_directory))


if __name__ == "__main__":
    unittest.main()
