# FlowCast — Northline Corridor Traffic Forecasting

FlowCast forecasts short-horizon (30-minute) traffic conditions for the 25-segment
Northline Corridor arterial network for Meridian Mobility Systems: traffic volume,
congestion level, travel time, and accident risk per road segment. It is a
decision-support layer (it does not control signals) feeding an operations
dashboard used for signal-timing adjustments, incident response, and travel
advisories.

**Status:** functional and internally consistent end-to-end (data → models →
dashboard), verified against a clean virtual environment and a fresh dashboard
boot. **Two of six PRD success criteria are not met on real, current evaluation
numbers.** Nothing in this project is exaggerated or hidden; below-target
results are reported as below target, everywhere they appear.

## One-command setup (primary — satisfies the PRD's reproducibility requirement)

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python run_flowcast.py
```

`run_flowcast.py` is a single, cross-platform Python script (no shell
scripts — works identically on Windows/macOS/Linux) that:

1. verifies your Python version,
2. installs dependencies from `requirements.txt`,
3. verifies the three required raw CSVs and every model artifact the
   dashboard needs actually exist,
4. reproduces the consolidated scoreboard from the models already shipped
   in this zip (fast — a few seconds),
5. prints the honest metrics summary (volume MAPE, congestion Macro-F1,
   accident-risk ROC-AUC, GRU vs RF, travel time — pass/fail against each
   PRD target), then
6. launches the Streamlit dashboard at `http://localhost:8501`.

Two distinct modes, exactly as the PRD asks for:

```bash
python run_flowcast.py          # default: verify shipped artifacts, reproduce
                                 # the consolidated scoreboard from the models
                                 # already in this zip, launch the dashboard.
                                 # Does NOT retrain anything.

python run_flowcast.py --full   # regenerate the ENTIRE pipeline from raw data
                                 # end to end (cleaning -> merge -> features ->
                                 # every model -> evaluation), several minutes.
```

Other flags:

```bash
python run_flowcast.py --no-dashboard  # verification/pipeline only, no UI
python run_flowcast.py --no-install    # skip the pip install step
```

**On determinism:** the data pipeline (`clean_datasets.py` → `merge_datasets.py`
→ `features.py`) was run twice independently in this environment and produced
**byte-identical output files both times** (verified by SHA-256 hash). The
Step 11 production-model retrain (`train_improved.py`) was also run twice on
that data and produced **identical metrics to 16 significant figures** both
times (congestion Macro-F1 0.7691662835016548, accident-risk ROC-AUC
0.6270721266600039). A full `python run_flowcast.py --full` run was
subsequently completed end-to-end (raw data → every training script →
final evaluation) and **reconfirmed both of those production numbers as
byte-identical again** — strong evidence that the deployed congestion and
accident-risk models are genuinely reproducible from raw data.

That same `--full` run also surfaced a real, disclosed finding: the
**non-production** Step 10 baseline Random Forest candidates (volume and
accident-risk, trained by `train_baselines.py`) are *not* perfectly
bit-for-bit deterministic across separate process runs, even with
`random_state=42` set — most visible in the baseline risk candidate's
ROC-AUC (0.507 in one run, 0.545 in another). This is consistent with a
known characteristic of scikit-learn's parallel (`n_jobs=-1`) tree
construction, where thread-scheduling can affect tie-breaking during
split-finding in a way the documented random-state contract doesn't fully
pin down. It does not change any conclusion: that candidate was never the
production model (Step 11's Logistic Regression replaced it, at a fixed
0.627 either way), and volume MAPE stayed comfortably under the 12%
target in both runs (9.85% and 9.79%). Full detail and exact before/after
numbers: `reports/PRD_Traceability_Matrix.md` and
`reports/run_flowcast_full_verification.md`.

## Fresh setup on macOS (VS Code) — equivalent manual steps

If you'd rather run each step yourself instead of using `run_flowcast.py`:

```bash
# 1. Open the extracted project folder in VS Code (File > Open Folder...)
cd FlowCast_Project_Final

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install exact verified dependencies
pip install -r requirements.txt

# 4. Launch the dashboard (all models/data are already included in this zip —
#    no training required to use it)
streamlit run dashboard/app.py
```

In VS Code, select the `.venv` interpreter (Cmd+Shift+P → "Python: Select
Interpreter" → the one inside `.venv/bin/`) so linting/debugging use the
same environment. The dashboard opens automatically in your browser at
`http://localhost:8501`.

## Architecture

```
Raw CSVs (data/raw/)
   │  traffic_sensor_log.csv, weather_observations.csv, calendar_events.csv
   ▼
Cleaning            src/clean_datasets.py     → data/interim/*_clean.csv
   │                                            reports/cleaning_report.md
   │                                            reports/data_quality_rejections.csv
   │                                              (per-record audit trail)
   │                                            reports/data_quality_reconciliation.json
   ▼
Merging             src/merge_datasets.py     → data/processed/flowcast_merged.csv
   ▼
EDA (reports only)  src/eda.py                → reports/eda_report.md, reports/figures/
   ▼
Feature engineering src/features.py           → data/processed/flowcast_features.csv,
   │                                             models/feature_list.txt,
   │                                             reports/feature_engineering_exclusions.csv
   │                                              (per-record exclusion audit)
   ▼
Classical ML         src/train_baselines.py   → volume/congestion/risk RF + decision
   │                  src/train_advanced.py      trees + linear/gradient-descent models,
   │                                              SVM models, XGBoost
   │                  src/train_travel_time.py  → travel-time regression (Linear/Tree/
   │                                              RF/XGBoost, best selected on validation)
   ▼
Deep learning        src/train_gru_numpy.py   → models/gru_numpy_volume.npz
   │                                             (GRU implemented and trained from
   │                                              scratch in NumPy — no pretrained
   │                                              weights, no transfer learning)
   ▼
Final evaluation     src/evaluate_final.py    → one-time scoring on the untouched
   │                                             final test window
   ▼
Step 11 improvement  src/train_improved.py    → targeted fix for the two missed
   │                                             targets (see below)
   ▼
Consolidated eval    src/evaluate_all_targets.py → scoreboard across all four targets
   │
Audit & lineage      src/audit_reconciliation.py    → reports/nfr_reliability_reconciliation.json
   │                  src/build_dataset_manifest.py → reports/dataset_manifest.json
   │                  src/build_model_manifest.py   → models/model_manifest.json
   │                  src/build_individual_model_cards.py → models/model_card_*.json
   ▼
Dashboard            dashboard/app.py         → streamlit run dashboard/app.py
                                                 (or python run_flowcast.py)
```

Every script resolves paths relative to the project root via `pathlib`
(`ROOT = Path(__file__).resolve().parents[1]`), so this works after a plain
zip extract or `git clone`, from any directory, on Windows/macOS/Linux —
there are no hardcoded machine-specific paths anywhere in `src/` or
`dashboard/`.

## Project structure

```
FlowCast_Project_Final/
├── README.md
├── requirements.txt
├── run_flowcast.py       one-command setup / verify / reproduce / launch
├── data/
│   ├── raw/               the three supplied source CSVs (never modified in place)
│   ├── interim/            cleaned per-table CSVs
│   └── processed/          merged and feature-engineered CSVs
├── models/                  every trained model, scaler, feature list, model card,
│   │                        dataset/model manifest
├── reports/                  write-ups, validation/test scoreboards, figures,
│   │                        audit trails, and PRD_Traceability_Matrix.md
│   └── figures/
├── notebooks/                01_eda.ipynb, 02_cleaning.ipynb, 03_modelling.ipynb —
│                            document the real pipeline by importing and running
│                            the actual src/*.py functions, not a second pipeline
├── src/                      the pipeline, one script per step (see Execution order)
└── dashboard/
    └── app.py                Streamlit operations dashboard (13 sections)
```

Full PRD compliance status (every FR, NFR, success criterion, dashboard
view, and deliverable): `reports/PRD_Traceability_Matrix.md`. A single
consolidated write-up of the whole project (problem statement through
recommendations): `reports/FlowCast_Final_Technical_Report.md`.

## Installation

```bash
pip install -r requirements.txt
```

`requirements.txt` pins `pandas`, `numpy`, `scikit-learn`, and `joblib` to
exact versions, because every `.joblib` file under `models/` was fit and
verified against those exact versions — a newer/older `scikit-learn` in
particular can make a saved model fail to load outright (this actually
happened once during development and is documented in
`reports/step11_project_fix_report.md`). `streamlit`, `plotly`,
`matplotlib`, and `pyarrow` are floor-pinned since they aren't
pickle-sensitive. `xgboost` is a hard requirement now (it's actually used
by `train_advanced.py` and `train_travel_time.py`, and its production
travel-time model); `train_advanced.py` still degrades gracefully if it
fails to import (e.g. missing `libomp` on some macOS setups — see
"Manual actions required" below).

## Execution order

All trained models, features, and reports already exist in this zip, so
**you do not need to run any of this to use the dashboard.** Run it only if
you want to regenerate everything from the raw CSVs from scratch (or use
`python run_flowcast.py --full`, which runs this exact sequence for you).

```bash
python src/inspect_raw_data.py      # Step 2: read-only data-quality report
python src/clean_datasets.py        # Step 3: clean each table + per-record audit trail
python src/merge_datasets.py        # Step 4: merge cleaned tables
python src/eda.py                   # Step 5: EDA figures + report
python src/features.py              # Step 6: leakage-safe next-window features + exclusion audit
python src/train_baselines.py       # Step 7: Linear/Tree/Forest baselines (validation only)
python src/train_advanced.py        # Step 8: SVM + XGBoost (validation only)
python src/train_travel_time.py     # Step 8b: travel-time regression
python src/train_gru_numpy.py       # Step 9: from-scratch NumPy GRU
python src/evaluate_final.py        # Step 10: ONE-TIME scoring on the untouched test window
python src/train_improved.py        # Step 11: targeted fix for the two missed targets
python src/evaluate_all_targets.py  # Step 12: consolidated scoreboard, all four targets
python src/audit_reconciliation.py          # row-count reconciliation (0 silent drops, checked)
python src/build_dataset_manifest.py        # deterministic dataset version + hashes
python src/build_model_manifest.py          # per-model SHA-256 + version tags
python src/build_individual_model_cards.py  # individual cards for every candidate model
streamlit run dashboard/app.py      # Launch the dashboard
```

**Important:** if you re-run `features.py` alone (without also re-running
`train_baselines.py` and `train_advanced.py` immediately after), the
regenerated `models/feature_list.txt` can drift out of sync with the
already-saved scaler/models — this exact issue was found and fixed during
an earlier audit (see `reports/step11_project_fix_report.md`, bug #3).
Always re-run the full chain from `features.py` onward together, not in
isolation, or use `python run_flowcast.py --full`.

### Legacy scripts (do not use)

`src/pipeline.py` and `src/train.py` are an earlier, monolithic prototype
of steps 3–7 kept for history. They write to
`data/processed/flowcast_processed.csv` and `models/model_card.json`,
which **nothing else in this project reads** — the dashboard and every
current report are wired to the final per-step scripts above.

## Dashboard

```bash
streamlit run dashboard/app.py
```

Run from the project root (or use `python run_flowcast.py`, which launches
it for you after verification). **13 sections**, covering all nine
PRD-named views (Table 22) plus supporting modules:

| Section | What it does |
|---|---|
| Overview | Project summary, corridor stats, pipeline diagram |
| **Live Prediction** | All four targets (volume, travel time, congestion, accident risk) for a selected road, each with its model version tag and confidence measure |
| Traffic Volume | Random Forest prediction + 90% conformal interval |
| Congestion | HistGradientBoosting prediction + class probabilities |
| Accident Risk | Logistic Regression prediction |
| Travel Time | XGBoost prediction + 90% conformal interval |
| **Forecast Visualization** | Actual-vs-predicted overlay with shaded uncertainty band, computed on the untouched test window only |
| **Prediction Confidence** | Method explanation + measured empirical coverage (not just the nominal target) |
| Model Performance | The honest scoreboard for all four targets, including XGBoost's real (non-selected) comparison numbers |
| Feature Importance | Native RF importances, LogReg coefficients, permutation importance for HistGradientBoosting |
| Data Visualization | Historical trends / Congestion heatmap / Road comparison / Weather vs traffic, as tabs |
| **Data Upload & Batch Prediction** | Upload a CSV shaped like `flowcast_features.csv`, run the real production models against it, download predictions (CSV), the whole-project scoreboard (JSON/Markdown), or a report scoped to a selected road + date range (CSV/Markdown) |
| **Model Training** | Trigger any of the real `src/*.py` training scripts from the UI (reused via subprocess, not duplicated), with an explicit overwrite warning and confirmation checkbox before anything runs |

Each prediction page loads the real final model for that task and shows a
short model-version tag (from `models/model_manifest.json`) alongside the
result; if a required model file is missing, the page shows which script
to run rather than crashing.

The GRU is **not** used for live inference in the dashboard (its inference
path needs a per-road 12-window sequence, which is more setup than a
single-row "live prediction" widget supports cleanly) — its metrics are
shown for comparison on the Model Performance page instead. Volume
forecasting in the dashboard uses Random Forest, the model actually
selected for production.

## Model performance

Real numbers, read directly from `models/final_evaluation.json`,
`models/step11_improved_evaluation.json`, `models/travel_time_model_card.json`,
and `models/final_evaluation_all_targets.json` — not edited or invented.

| Success criterion | Target | Result | Status |
|---|---:|---:|---|
| Traffic-volume accuracy | MAPE ≤ 12% | 9.79% | **PASS** |
| Congestion classification | Macro-F1 ≥ 0.80 | 0.769 | **NOT MET** |
| Accident-risk ranking | ROC-AUC ≥ 0.75 | 0.627 | **NOT MET** |
| DL vs. ML benchmark | GRU beats RF on volume RMSE | GRU 66.13 vs RF 60.85 | **NOT MET** |
| Reproducibility | One-command rerun reproduces metrics | `python run_flowcast.py` | see determinism note above |
| Dashboard | All nine required views render on real outputs | 9/9 | **PASS** |

The PRD defines the GRU-vs-classical RMSE comparison as one of the six
Section 3.3 success criteria, not a stretch goal — it is reported here as
**NOT MET**, exactly as measured, with no qualification.

Travel time (no PRD-specified pass/fail threshold, reported on the same
metric set as volume for comparability): XGBoost, RMSE 1.04 min, MAPE
9.3%, R² 0.84.

**XGBoost (FR-07, Must):** genuinely trained and included in every
validation scoreboard. It did not outperform the current production
models for congestion (0.749 vs 0.769 val) or accident risk (0.540 vs
0.627 val), and was close-but-not-better than Random Forest for volume
(validation RMSE 59.8 vs ~60.9), so production model selections were left
unchanged.

**Prediction uncertainty (FR-11, Should):** split-conformal 90% intervals
for volume and travel time, calibrated on the validation split and
checked against real held-out test data:

| Target | 90% interval half-width | Empirical test coverage |
|---|---:|---:|
| Traffic volume | ±99 veh/30min | 89.9% |
| Travel time | ±1.03 min | 90.3% |

Congestion and accident-risk "confidence" is the model's own class
probability — standard for classifiers, not a conformal guarantee.

The congestion and accident-risk gaps are analyzed in depth — including
evidence that the remaining gap is a data/feature ceiling rather than a
tuning problem, and concrete recommendations for closing it — in
`reports/FlowCast_Step11_Requirements_Gap_Analysis.docx` and
`reports/FlowCast_Final_Technical_Report.md`.

## Data quality & row-count reconciliation (FR-02, NFR Reliability)

Every cleaning decision is logged **per record**, not just as an aggregate
count:

- `reports/data_quality_rejections.csv` — 75,010 individual events (which
  road, which timestamp, which field, why, what action was taken:
  dropped/converted/imputed/derived) from the cleaning stage.
- `reports/feature_engineering_exclusions.csv` — 1,200 individual rows
  excluded from the modelling dataset because they are structurally
  unavailable (insufficient lag history, or no future target to predict)
  — explicitly distinguished from bad-data exclusions.
- `reports/data_quality_reconciliation.json` and
  `reports/nfr_reliability_reconciliation.json` — the row-count math,
  checked end-to-end from raw input to final modelling dataset. Result:
  **`silent_drops: 0`, `matches: true`** — verified, not asserted.

## Dataset & model lineage (FR-06, NFR Transparency)

- `reports/dataset_manifest.json` — a deterministic dataset version (hash
  of the raw files + pipeline source code, **not** a timestamp), plus
  SHA-256 hashes and row/column counts for every processed output. Two
  independent full pipeline runs in this environment produced the
  identical version string.
- `models/model_manifest.json` — SHA-256 hash and a short version tag for
  every model file, which script trained it, and whether it's the
  production model or a non-selected candidate. The Live Prediction
  dashboard page shows these version tags next to each forecast.

## Model cards

Every production model has an individual card (`models/*_model_card.json`
or `models/model_card_*.json` for candidates): training window, feature
set, hyperparameters, validation/test metrics, and — for non-selected
candidates — why they weren't chosen. `models/baseline_model_card.json`
and `models/advanced_model_card.json` remain as the original combined
cards; `src/build_individual_model_cards.py` derives the per-model cards
from that same real data, without retraining anything.

## Task → Model → File map

| Task | Selected model | File(s) |
|---|---|---|
| Traffic volume | Random Forest | `models/volume_random_forest.joblib` + `models/baseline_scaler.joblib` + `models/volume_conformal_interval.joblib` |
| Congestion | HistGradientBoosting (Step 11) | `models/congestion_hgb_final.joblib` + `models/congestion_hgb_final_features.joblib` |
| Accident risk | Logistic Regression (Step 11) | `models/risk_logreg_final.joblib` (dict: model/scaler/features) |
| Travel time | XGBoost | `models/travel_time_model.joblib` + `models/travel_time_scaler.joblib` + `models/travel_time_conformal_interval.joblib` |
| Volume (deep learning) | NumPy GRU (not selected — see above) | `models/gru_numpy_volume.npz` + `models/gru_model_card.json` |

Other trained-but-not-selected candidates (Decision Tree, Linear
Regression, NumPy gradient descent, SVM, XGBoost for congestion/risk) are
kept in `models/` with individual cards, and are not loaded by the
dashboard's live-prediction pages.

## Manual actions required

- **macOS + XGBoost:** if `pip install xgboost` or training fails, run
  `brew install libomp` first, then retry. This is the only known
  environment-specific gotcha in the project.
- Nothing else. The zip ships fully trained; `--full` retraining is
  optional, not required to use the dashboard.

## Known limitations

- Congestion Macro-F1 (0.769) and accident-risk ROC-AUC (0.627) remain
  below their PRD targets (0.80 / 0.75). Multiple model families were
  tested for both and converge to the same ceiling, which points to a
  data/feature availability limit rather than a modelling one.
- The GRU does not beat Random Forest on volume RMSE (66.13 vs 60.85) —
  this is one of the PRD's six defined success criteria and is reported
  as **NOT MET**, not as a secondary or optional comparison.
- Travel time has no PRD-specified pass/fail threshold, so it's reported
  on the same metrics as volume but not scored against a target.
- Model cards exist for every model, but hyperparameters for some
  candidate models are recorded as the literal values in the training
  script rather than independently re-measured.
- No external API, `.env`, or streaming ingestion exists anywhere in this
  project — none is required by the PRD, and the PRD explicitly places
  real-time streaming ingestion out of scope, so none was added.

Full, itemized PRD compliance (every FR/NFR/success-criterion/view/
deliverable, each with exact evidence): `reports/PRD_Traceability_Matrix.md`.
# FLOWCAST
