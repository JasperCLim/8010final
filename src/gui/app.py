"""Tkinter interface for SweetSpot trace simulation and energy estimates."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import joblib

from src.simulation.trace_simulator import (
    SimulationResult,
    WorkloadScenario,
    load_scenarios,
    simulate_trace_replay,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "model" / "energy_predictor" / "random_forest.joblib"


def format_result(result: SimulationResult) -> str:
    """Format simulation outputs with their measurement/simulation boundary."""
    scenario = result.scenario
    return (
        f"Selected model: {scenario.model}\n"
        f"Workload: {scenario.label}\n"
        f"Trace samples: {result.sample_count:,} over "
        f"{result.trace_duration_seconds:,.2f} seconds\n\n"
        f"Per measured workload\n"
        f"  Dataset summary energy: {scenario.measured_energy_kwh:.8f} kWh\n"
        f"  Integrated GPU trace energy: {result.trace_energy_kwh_per_job:.8f} kWh\n"
        f"  ML model estimate: {result.predicted_energy_kwh_per_job:.8f} kWh\n"
        f"  Average / peak GPU power: {result.average_gpu_power_watts:.1f} W / "
        f"{result.peak_gpu_power_watts:.1f} W\n\n"
        f"Sequential replay x {result.repeats:,}\n"
        f"  Trace-integrated energy: {result.repeated_trace_energy_kwh:.8f} kWh\n"
        f"  Scaled ML estimate: {result.repeated_prediction_energy_kwh:.8f} kWh\n"
        f"  Replayed duration: {result.repeated_duration_seconds:,.2f} seconds\n\n"
        "Replay assumes identical, sequential copies of this trace. It does not "
        "model concurrency, queueing, cooling, or data-center overhead."
    )


class SweetSpotApp:
    def __init__(
        self,
        root: tk.Tk,
        scenarios: list[WorkloadScenario],
        predictor: Any,
    ) -> None:
        self.root = root
        self.scenarios = scenarios
        self.predictor = predictor
        self.models = sorted({scenario.model for scenario in scenarios})

        root.title("SweetSpot Energy Simulation")
        root.geometry("800x650")
        root.minsize(720, 600)

        content = ttk.Frame(root, padding=22)
        content.pack(fill="both", expand=True)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(5, weight=1)

        ttk.Label(
            content,
            text="SweetSpot Workload Simulator",
            font=("Segoe UI", 18, "bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ttk.Label(
            content,
            text=(
                "Choose a measured workload, replay its GPU power trace, and "
                "compare trace integration with the trained energy predictor."
            ),
            wraplength=740,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 18))

        ttk.Label(content, text="Model").grid(row=2, column=0, sticky="w", pady=6)
        self.model_var = tk.StringVar(value=self.models[0])
        self.model_selector = ttk.Combobox(
            content,
            textvariable=self.model_var,
            values=self.models,
            state="readonly",
        )
        self.model_selector.grid(row=2, column=1, sticky="ew", pady=6)
        self.model_selector.bind("<<ComboboxSelected>>", self._refresh_scenarios)

        ttk.Label(content, text="Measured workload scenario").grid(
            row=3, column=0, sticky="w", pady=6
        )
        self.scenario_var = tk.StringVar()
        self.scenario_selector = ttk.Combobox(
            content, textvariable=self.scenario_var, state="readonly"
        )
        self.scenario_selector.grid(row=3, column=1, sticky="ew", pady=6)

        ttk.Label(content, text="Sequential replay count").grid(
            row=4, column=0, sticky="w", pady=6
        )
        self.repeats_var = tk.StringVar(value="1")
        self.repeats_selector = ttk.Spinbox(
            content,
            from_=1,
            to=1000,
            increment=1,
            textvariable=self.repeats_var,
            width=12,
        )
        self.repeats_selector.grid(row=4, column=1, sticky="w", pady=6)

        self.result_text = tk.Text(
            content,
            wrap="word",
            height=16,
            padx=12,
            pady=12,
            state="disabled",
            font=("Consolas", 10),
        )
        self.result_text.grid(
            row=5, column=0, columnspan=2, sticky="nsew", pady=(14, 12)
        )

        buttons = ttk.Frame(content)
        buttons.grid(row=6, column=0, columnspan=2, sticky="ew")
        ttk.Button(
            buttons, text="Run trace simulation", command=self._run_simulation
        ).pack(side="left")
        ttk.Label(
            buttons,
            text="Trace replay is not a concurrency or data-center simulation.",
            wraplength=490,
        ).pack(side="left", padx=14)
        self._refresh_scenarios()

    def _refresh_scenarios(self, _event: tk.Event | None = None) -> None:
        model = self.model_var.get()
        self.visible_scenarios = [
            scenario for scenario in self.scenarios if scenario.model == model
        ]
        labels = [scenario.label for scenario in self.visible_scenarios]
        self.scenario_selector.configure(values=labels)
        self.scenario_var.set(labels[0] if labels else "")

    def _run_simulation(self) -> None:
        selected_label = self.scenario_var.get()
        scenario = next(
            (
                scenario
                for scenario in self.visible_scenarios
                if scenario.label == selected_label
            ),
            None,
        )
        if scenario is None:
            messagebox.showerror("No workload selected", "Choose a workload scenario.")
            return

        try:
            repeats = int(self.repeats_var.get())
            result = simulate_trace_replay(scenario, repeats, self.predictor)
        except (OSError, ValueError, KeyError, TypeError) as error:
            messagebox.showerror("Simulation failed", str(error))
            return

        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", format_result(result))
        self.result_text.configure(state="disabled")


def main() -> None:
    scenarios = load_scenarios()
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Train it with: python -m src.prediction.train_energy_model"
        )
    predictor = joblib.load(MODEL_PATH)
    root = tk.Tk()
    SweetSpotApp(root, scenarios, predictor)
    root.mainloop()


if __name__ == "__main__":
    main()
