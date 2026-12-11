"""Replay measured SweetSpot GPU traces as repeated inference workloads."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.engineer_features import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_ROOT,
    NUMERIC_FEATURES,
    build_feature_frame,
)


TRACE_FILENAME = re.compile(r"^(\d+)in_(\d+)out_(\d+)req_(\d+)bs\.csv$")
TRACE_COLUMNS = ("Timestamp (ms)", "gpu_power", "gpu_clock")


@dataclass(frozen=True)
class WorkloadScenario:
    """A workload with both a summary measurement and a GPU trace."""

    model: str
    input_tokens: int
    output_tokens: int
    request_count: int
    batch_size: int
    max_runtime_tokens: int
    measured_energy_kwh: float
    trace_path: Path

    @property
    def label(self) -> str:
        return (
            f"{self.input_tokens} input / {self.output_tokens} output tokens, "
            f"{self.request_count} requests, batch {self.batch_size}"
        )

    def prediction_features(self) -> dict[str, Any]:
        tokens_per_request = self.input_tokens + self.output_tokens
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "batch_size": self.batch_size,
            "request_count": self.request_count,
            "max_runtime_tokens": self.max_runtime_tokens,
            "tokens_per_request": tokens_per_request,
            "output_input_ratio": self.output_tokens / self.input_tokens,
            "total_workload_tokens": tokens_per_request * self.request_count,
            "model": self.model,
        }


@dataclass(frozen=True)
class SimulationResult:
    """Measured-trace replay results for a requested number of repeated jobs."""

    scenario: WorkloadScenario
    repeats: int
    sample_count: int
    trace_duration_seconds: float
    average_gpu_power_watts: float
    peak_gpu_power_watts: float
    trace_energy_kwh_per_job: float
    predicted_energy_kwh_per_job: float

    @property
    def repeated_trace_energy_kwh(self) -> float:
        return self.trace_energy_kwh_per_job * self.repeats

    @property
    def repeated_prediction_energy_kwh(self) -> float:
        return self.predicted_energy_kwh_per_job * self.repeats

    @property
    def repeated_duration_seconds(self) -> float:
        return self.trace_duration_seconds * self.repeats


def load_scenarios(data_root: Path = DEFAULT_DATA_ROOT) -> list[WorkloadScenario]:
    """Join trace files to their measured workload rows and return the catalog."""
    data_root = Path(data_root)
    features = build_feature_frame(data_root)
    summary_by_model: dict[str, dict[tuple[int, int, int, int], dict[str, Any]]] = {}

    for row in features.to_dict(orient="records"):
        model = str(row["model"])
        key = (
            int(row["input_tokens"]),
            int(row["output_tokens"]),
            int(row["request_count"]),
            int(row["batch_size"]),
        )
        model_rows = summary_by_model.setdefault(model, {})
        if key in model_rows:
            raise ValueError(f"Duplicate workload summary for {model}: {key}")
        model_rows[key] = row

    scenarios = []
    for model_directory in sorted(path for path in data_root.iterdir() if path.is_dir()):
        model = model_directory.name
        trace_directory = model_directory / "traces"
        if not trace_directory.is_dir():
            continue

        for trace_path in sorted(trace_directory.glob("*.csv")):
            match = TRACE_FILENAME.fullmatch(trace_path.name)
            if match is None:
                raise ValueError(f"Unrecognized SweetSpot trace filename: {trace_path}")
            input_tokens, output_tokens, request_count, batch_size = map(
                int, match.groups()
            )
            key = (input_tokens, output_tokens, request_count, batch_size)
            try:
                row = summary_by_model[model][key]
            except KeyError as error:
                raise ValueError(
                    f"No matching workload summary for trace {trace_path}"
                ) from error

            scenarios.append(
                WorkloadScenario(
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    request_count=request_count,
                    batch_size=batch_size,
                    max_runtime_tokens=int(row["max_runtime_tokens"]),
                    measured_energy_kwh=float(row["energy_kwh"]),
                    trace_path=trace_path,
                )
            )

    if not scenarios:
        raise FileNotFoundError(f"No SweetSpot trace files found in {data_root}")
    return scenarios


def simulate_trace_replay(
    scenario: WorkloadScenario,
    repeats: int,
    predictor: Any,
) -> SimulationResult:
    """Integrate GPU power over a recorded trace and replay it ``repeats`` times.

    Repeats are modeled as sequential copies of the same measured workload.
    No new GPU behavior, contention, or power variation is generated.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    trace = pd.read_csv(scenario.trace_path)
    missing_columns = sorted(set(TRACE_COLUMNS) - set(trace.columns))
    if missing_columns:
        raise ValueError(
            f"{scenario.trace_path} is missing trace columns: {missing_columns}"
        )
    trace = trace.loc[:, list(TRACE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    values = trace.to_numpy(dtype=float)
    if len(trace) < 2:
        raise ValueError(f"{scenario.trace_path} must contain at least two samples")
    if not np.isfinite(values).all():
        raise ValueError(f"{scenario.trace_path} contains invalid trace values")

    timestamps_ms = values[:, 0]
    gpu_power_watts = values[:, 1]
    gpu_clock = values[:, 2]
    if np.any(np.diff(timestamps_ms) <= 0):
        raise ValueError(f"{scenario.trace_path} timestamps must strictly increase")
    if np.any(timestamps_ms < 0) or np.any(gpu_power_watts < 0) or np.any(gpu_clock < 0):
        raise ValueError(f"{scenario.trace_path} contains negative measurements")

    elapsed_seconds = float((timestamps_ms[-1] - timestamps_ms[0]) / 1000.0)
    power_integral_joules = float(
        np.sum(
            (gpu_power_watts[1:] + gpu_power_watts[:-1])
            * (np.diff(timestamps_ms) / 1000.0)
            / 2.0
        )
    )
    trace_energy_kwh = power_integral_joules / 3_600_000.0
    prediction_input = pd.DataFrame(
        [scenario.prediction_features()],
        columns=[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES],
    )
    predicted_energy_kwh = float(predictor.predict(prediction_input)[0])
    if not np.isfinite(predicted_energy_kwh) or predicted_energy_kwh < 0:
        raise ValueError("The energy predictor returned an invalid estimate")

    return SimulationResult(
        scenario=scenario,
        repeats=repeats,
        sample_count=len(trace),
        trace_duration_seconds=elapsed_seconds,
        average_gpu_power_watts=power_integral_joules / elapsed_seconds,
        peak_gpu_power_watts=float(gpu_power_watts.max()),
        trace_energy_kwh_per_job=trace_energy_kwh,
        predicted_energy_kwh_per_job=predicted_energy_kwh,
    )
