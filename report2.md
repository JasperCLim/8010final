# Simulation and GUI progress

## Completed in this phase

Added a trace-replay simulator and a desktop GUI, using new source files only.
The project protocol notebook, `README.md`, and existing feature/training code
were not edited.

### Trace simulation

`src/simulation/trace_simulator.py` joins each trace filename to its matching
SweetSpot workload summary, reads timestamped GPU power/clock samples, checks
the trace data, and integrates GPU power over time with the trapezoidal rule.
It reports per-workload trace energy, average and peak GPU power, and duration.
It also runs the existing trained predictor on the corresponding workload.

The repeat control models sequential copies of one recorded workload. It
scales trace energy, predictor estimate, and duration by the repeat count. It
does **not** invent new power samples or model concurrent requests, queueing,
cooling, or data-center overhead. The source trace and dataset summary energy
are shown separately because the trace-integrated GPU measurement may not
cover exactly the same energy boundary as the dataset's summary measure.

The local dataset has **1,764 trace files**, all with a matching summary row.
Each trace contains at least two samples. Trace sample counts range from 5 to
16,573.

### Desktop GUI

`src/gui/app.py` provides a Tkinter interface for selecting a model and one of
its measured input/output/request/batch scenarios, choosing a sequential
repeat count, and viewing the simulated outputs alongside the ML estimate.
It requires the trained model generated in the previous phase.

Start it from the project root after installing the dependencies and training
the model:

```powershell
python -m src.prediction.train_energy_model
python -m src.gui.app
```

### Structure added

```text
src/
  simulation/
    __init__.py
    trace_simulator.py
  gui/
    __init__.py
    app.py
tests/
  test_gui.py
  test_trace_simulator.py
report2.md
```

## Verification

The tests cover GUI result formatting, GPU power integration, repeat scaling,
prediction input, and invalid repeat/timestamp handling. Run all tests with:

```powershell
python -m unittest discover -s tests -v
```

All **7 tests pass**. A real-data smoke run loaded all 1,764 trace scenarios
and replayed one workload successfully. Tkinter widgets initialized and the
GUI simulation callback rendered a result using the local trained model. A
visual review of the window in the target desktop environment remains useful.

## Boundaries and next steps

- The replay and ML output are estimates based on recorded workloads. The
  trained regressor has not been evaluated on held-out data yet.
- Replay repeats are strictly sequential and linear; they are not a
  data-center scheduler or a concurrent workload simulator.
- The simulation integrates GPU power samples only. It does not estimate
  facility overhead, CPU/memory consumption, cooling, water use, carbon
  intensity, or prompt semantic quality.
- Next: evaluate the predictor using workload-aware train/test separation,
  compare against a simple baseline, inspect errors by model and workload,
  then decide what additional state/constraints a dynamic scheduling
  simulation needs. Manually run the GUI and verify scenario selection and
  displayed results.