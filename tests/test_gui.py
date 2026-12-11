import unittest
from pathlib import Path

from src.gui.app import format_result
from src.simulation.trace_simulator import SimulationResult, WorkloadScenario


class GuiFormattingTests(unittest.TestCase):
    def test_result_labels_measurements_and_sequential_replay(self) -> None:
        scenario = WorkloadScenario(
            model="sample-model",
            input_tokens=100,
            output_tokens=50,
            request_count=10,
            batch_size=8,
            max_runtime_tokens=2048,
            measured_energy_kwh=1.0,
            trace_path=Path("trace.csv"),
        )
        result = SimulationResult(
            scenario=scenario,
            repeats=2,
            sample_count=3,
            trace_duration_seconds=1.0,
            average_gpu_power_watts=200.0,
            peak_gpu_power_watts=300.0,
            trace_energy_kwh_per_job=0.0001,
            predicted_energy_kwh_per_job=0.0002,
        )

        output = format_result(result)

        self.assertIn("Dataset summary energy: 1.00000000 kWh", output)
        self.assertIn("Integrated GPU trace energy: 0.00010000 kWh", output)
        self.assertIn("ML model estimate: 0.00020000 kWh", output)
        self.assertIn("Sequential replay x 2", output)
        self.assertIn("does not model concurrency", output)


if __name__ == "__main__":
    unittest.main()
