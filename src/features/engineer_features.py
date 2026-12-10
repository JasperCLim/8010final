"""Build workload-level features from the SweetSpot model summary CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "SweetSpot"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "energy_features.csv"

SOURCE_COLUMNS = {
    "Input Length": "input_tokens",
    "Output Length": "output_tokens",
    "Max Batch Size": "batch_size",
    "Number of requests": "request_count",
    "Max Runtime Tokens": "max_runtime_tokens",
    "Energy (KJ)": "energy_kj",
}
NUMERIC_FEATURES = [
    "input_tokens",
    "output_tokens",
    "batch_size",
    "request_count",
    "max_runtime_tokens",
    "tokens_per_request",
    "output_input_ratio",
    "total_workload_tokens",
]
CATEGORICAL_FEATURES = ["model"]
TARGET_COLUMN = "energy_kwh"


def build_feature_frame(data_root: Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load measured model summaries and derive workload-level features."""
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"SweetSpot data directory not found: {data_root}")

    summary_files = sorted(
        path
        for model_dir in data_root.iterdir()
        if model_dir.is_dir()
        for path in model_dir.glob("*.csv")
    )
    if not summary_files:
        raise FileNotFoundError(f"No model summary CSV files found in {data_root}")

    feature_frames = []
    for summary_path in summary_files:
        summary = pd.read_csv(summary_path)
        missing_columns = sorted(set(SOURCE_COLUMNS) - set(summary.columns))
        if missing_columns:
            raise ValueError(
                f"{summary_path} is missing required columns: {missing_columns}"
            )

        model_frame = summary[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)
        for column in SOURCE_COLUMNS.values():
            model_frame[column] = pd.to_numeric(model_frame[column], errors="coerce")

        numeric_values = model_frame[list(SOURCE_COLUMNS.values())]
        if numeric_values.isna().any().any():
            raise ValueError(f"{summary_path} contains missing or non-numeric values")
        if not np.isfinite(numeric_values.to_numpy()).all():
            raise ValueError(f"{summary_path} contains non-finite numeric values")
        if (model_frame[["input_tokens", "output_tokens"]] <= 0).any().any():
            raise ValueError(f"{summary_path} contains non-positive token lengths")
        if (model_frame[["batch_size", "request_count"]] <= 0).any().any():
            raise ValueError(f"{summary_path} contains non-positive workload settings")
        if (model_frame["energy_kj"] <= 0).any():
            raise ValueError(f"{summary_path} contains non-positive energy measurements")

        model_frame["model"] = summary_path.parent.name
        model_frame["tokens_per_request"] = (
            model_frame["input_tokens"] + model_frame["output_tokens"]
        )
        model_frame["output_input_ratio"] = (
            model_frame["output_tokens"] / model_frame["input_tokens"]
        )
        model_frame["total_workload_tokens"] = (
            model_frame["tokens_per_request"] * model_frame["request_count"]
        )
        model_frame[TARGET_COLUMN] = model_frame["energy_kj"] / 3600.0
        feature_frames.append(model_frame)

    features = pd.concat(feature_frames, ignore_index=True)
    return features[
        ["model", *NUMERIC_FEATURES, "energy_kj", TARGET_COLUMN]
    ]


def main() -> None:
    features = build_feature_frame()
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    print(
        f"Wrote {len(features)} workload rows across "
        f"{features['model'].nunique()} models to {DEFAULT_OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
