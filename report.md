# Sustainable AI project progress

## Project direction

The project protocol describes an energy estimator and prompt-optimization
workflow for LLM inference. This phase implements the first two data/ML steps:
feature engineering and supervised energy-model training. The notebook and
the existing `README.md` were treated as read-only.

The selected source is the SweetSpot dataset in `data/SweetSpot`. Its model
summary CSVs contain measured workload settings and energy use. Its trace CSVs
contain GPU power/clock samples and are available for later simulation or
analysis; this initial predictor uses the summary measurements.

## Progress completed

1. **Feature engineering:** Added `src/features/engineer_features.py`. It
   combines the model summary CSVs, validates the required numeric fields,
   derives workload token totals and output/input ratio, keeps model identity,
   and converts measured energy from kJ to kWh. Prompt text is absent from the
   dataset, so linguistic complexity and embeddings are not engineered here.
2. **Model training:** Added `src/prediction/train_energy_model.py`. It trains
   a scikit-learn Random Forest regressor using workload sizes, request and
   batch settings, runtime token limit, derived workload features, and a
   one-hot encoded model name. The target is kWh per measured workload.
3. **Focused tests:** Added `tests/test_feature_engineering.py` for feature
   derivation, energy conversion, training smoke coverage, and invalid input.

The initial data inspection found **13 model summary files and 1,764 workload
rows**. Coverage is uneven: most models have 49 rows, while
`Llama-3.2-1B-Instruct` has 1,176. Several models vary only in input/output
length, so the training data does not yet support strong claims about
generalization across every batch size or request count.

The complete feature-generation and training commands ran successfully on
all 1,764 rows. All **3 focused tests passed**. The saved pipeline and feature
table were created locally; evaluation metrics were intentionally deferred to
the next phase.

## Project structure added

```text
data/
  SweetSpot/                         # Existing source dataset; unchanged
  processed/energy_features.csv      # Generated feature table
src/
  features/engineer_features.py
  prediction/train_energy_model.py
model/
  energy_predictor/
    random_forest.joblib             # Trained pipeline
    metadata.json
tests/
  test_feature_engineering.py
requirements.txt
report.md
```

Run the stages from the project root in order:

```powershell
python -m pip install -r requirements.txt
python -m src.features.engineer_features
python -m src.prediction.train_energy_model
python -m unittest discover -s tests
```

The trained pipeline and metadata are generated under
`model/energy_predictor/`; the engineered table is generated under
`data/processed/`. The source dataset is only read.

## Current boundary and next steps

This model is an initial supervised predictor, not yet validated for use. It
is trained on all available labeled rows; no held-out evaluation, model
comparison, or benchmarking has been done in this phase. The dataset provides
workload token lengths rather than real prompts, and does not provide the
protocol's model-layer, training-time, or FLOPs/hour inputs. The estimator
therefore predicts from measured inference workload settings instead of those
mock GUI parameters.

Next, as requested for the following phase:

1. Develop the workload simulation around the measured traces and define
   clearly which conditions are measured versus simulated.
2. Evaluate the predictor with a leakage-aware held-out split, report suitable
   regression metrics and compare against a simple baseline.
3. Benchmark inference and inspect model/workload coverage before presenting
   estimates as reliable.
4. Then consider a prompt-facing interface, prompt tokenization/complexity,
   and a recommendation strategy. Semantic equivalence needs separate data
   and validation; this dataset alone cannot establish that a rewritten prompt
   preserves meaning.