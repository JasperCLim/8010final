import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.simulation.trace_simulator import (
    WorkloadScenario,
    load_scenarios,
    simulate_trace_replay,
)


class ConstantPredictor:
    def __init__(self, value: float) -> None:
        self.value = value
        self.input: pd.DataFrame | None = None

    def predict(self, features: pd.DataFrame) -> list[float]:
        self.input = features.copy()
        return [self.value]


class TraceSimulatorTests(unittest.TestCase):
    def _create_dataset(self, root: Path) -> Path:
        model_dir = root / "sample-model"
        trace_dir = model_dir / "traces"
        trace_dir.mkdir(parents=True)
        pd.DataFrame(
            {
                "Input Length": [100],
                "Output Length": [50],
                "Max Batch Size": [8],
                "Number of requests": [10],
                "Max Runtime Tokens": [2048],
                "Energy (KJ)": [3600],
            }
        ).to_csv(model_dir / "sample-model.csv", index=False)
        pd.DataFrame(
            {
                "Timestamp (ms)": [0, 1000],
                "gpu_power": [100, 300],
                "gpu_clock": [1000, 1100],
            }
        ).to_csv(trace_dir / "100in_50out_10req_8bs.csv", index=False)
        return root

    def test_replays_trace_integrates_power_and_scales_sequential_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            scenarios = load_scenarios(self._create_dataset(Path(temporary_directory)))
            predictor = ConstantPredictor(0.0001)

            result = simulate_trace_replay(scenarios[0], 3, predictor)

        self.assertAlmostEqual(result.trace_energy_kwh_per_job, 200 / 3_600_000)
        self.assertAlmostEqual(result.average_gpu_power_watts, 200)
        self.assertEqual(result.peak_gpu_power_watts, 300)
        self.assertEqual(result.repeats, 3)
        self.assertAlmostEqual(
            result.repeated_trace_energy_kwh, 3 * 200 / 3_600_000
        )
        self.assertAlmostEqual(result.repeated_duration_seconds, 3)
        self.assertEqual(predictor.input.iloc[0]["model"], "sample-model")

    def test_rejects_non_positive_repeat_count(self) -> None:
        scenario = WorkloadScenario(
            model="sample-model",
            input_tokens=100,
            output_tokens=50,
            request_count=10,
            batch_size=8,
            max_runtime_tokens=2048,
            measured_energy_kwh=1,
            trace_path=Path("unused.csv"),
        )

        with self.assertRaisesRegex(ValueError, "positive integer"):
            simulate_trace_replay(scenario, 0, ConstantPredictor(0.1))

    def test_rejects_non_increasing_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = self._create_dataset(Path(temporary_directory))
            trace_path = (
                root / "sample-model" / "traces" / "100in_50out_10req_8bs.csv"
            )
            pd.DataFrame(
                {
                    "Timestamp (ms)": [0, 0],
                    "gpu_power": [100, 300],
                    "gpu_clock": [1000, 1100],
                }
            ).to_csv(trace_path, index=False)
            scenario = load_scenarios(root)[0]

            with self.assertRaisesRegex(ValueError, "timestamps must strictly increase"):
                simulate_trace_replay(scenario, 1, ConstantPredictor(0.1))


if __name__ == "__main__":
    unittest.main()
