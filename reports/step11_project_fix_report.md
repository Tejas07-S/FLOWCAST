# FlowCast Step 11 — project consistency audit & fix report

Full audit of the shipped project (every `.py` file, `README.md`,
`requirements.txt`, `dashboard/app.py`, every file under `models/`,
`data/`, and `reports/`) against the actual dependency chain:

```
raw data → cleaning → merge → EDA → features → baselines → advanced →
GRU → final evaluation → Step 11 → dashboard
```

Four real problems were found and fixed. All fixes were verified by
actually running the affected code (Streamlit boot + HTTP 200, every
dashboard page's model-loading and prediction logic executed directly,
every `.joblib` file round-tripped through `joblib.load`) — not just
inspected by reading.

## Problem 1 — Dashboard referenced files that don't exist

**Problem:** `dashboard/app.py` loaded `data/processed/flowcast_processed.csv`,
`models/model_card.json`, `models/volume_rf.joblib`, and
`models/risk_rf.joblib`. None of these are produced by the current
pipeline; the dashboard would fail immediately on `Live prediction` and
`Feature importance`, and the "Model performance" page would silently
show nothing useful even when it didn't crash.

**Cause:** the dashboard was written against an early, monolithic
prototype (`src/pipeline.py` + `src/train.py`) and never updated when the
project moved to the current per-step pipeline (`features.py` →
`train_baselines.py` → `train_advanced.py` → `train_gru_numpy.py` →
`evaluate_final.py` → `train_improved.py`).

**Fix:** rewrote `dashboard/app.py` to load the real final artifacts:
`volume_random_forest.joblib` (+ `baseline_scaler.joblib`) for volume,
`congestion_hgb_final.joblib` (+ its feature list) for congestion,
`risk_logreg_final.joblib` for accident risk, and
`models/final_evaluation.json` / `models/step11_improved_evaluation.json`
for the Model Performance page. Every model-loading call is wrapped so a
missing file shows "run this script" instead of a traceback.

## Problem 2 — one model file was unloadable outside its training script

**Problem:** `models/volume_numpy_gradient_descent.joblib` raised
`Can't get attribute 'NumpyGradientDescent' on <module '__main__'>` when
loaded from any script other than `train_baselines.py` itself.

**Cause:** the `NumpyGradientDescent` class was defined inline inside
`train_baselines.py`. When that script is executed directly, Python
registers the class under `__main__`, and joblib/pickle stores objects by
their import path — so the pickle can only be reloaded from that exact
`__main__` context, never from the dashboard or any other script.

**Fix:** moved the class into its own module, `src/numpy_gradient_descent.py`,
and updated `train_baselines.py` to `from numpy_gradient_descent import
NumpyGradientDescent`. Regenerated the one affected pickle (same
hyperparameters, same training data/split — this is a re-save, not a
retrain with different logic) and confirmed it now loads correctly from
an external script.

## Problem 3 — `models/feature_list.txt` didn't match the deployed models (most serious)

**Problem:** `models/feature_list.txt` listed 46 engineered feature
columns (the current output of `features.py`), but
`models/baseline_scaler.joblib` and every Step 7/8 model
(`volume_random_forest`, `congestion_random_forest`, `risk_random_forest`,
the decision trees, the SVM models, the advanced scaler) were actually
fit on an **older 36-column schema** (`day_of_week` instead of
`dow_sin`/`dow_cos`, `traffic_volume_rolling_4` instead of the
mean/std/8-window split, no `capacity_headroom` or interaction columns).
Any code trusting `feature_list.txt` — including a first draft of the
dashboard fix and a first attempt at re-saving the gradient-descent
model — would select the wrong columns and crash or silently
mis-predict.

**Cause:** `features.py` was edited after the Step 7/8 models were
trained (adding `dow_sin`/`dow_cos`, `capacity_headroom`, and the
mean/std/8-window rolling split, plus backward-compatible column aliases
so the *old* models would still find their original column names in the
data). `features.py`'s `run()` unconditionally overwrites
`feature_list.txt` with whatever the current feature set is, but
`train_baselines.py`/`train_advanced.py` were never re-run afterward to
bring the scaler and models into sync with that new file — so the "docs"
(`feature_list.txt`) and the deployed models silently diverged.

**Fix, and why this approach:** per the project constraint to avoid
unnecessary retraining and preserve existing valid results, the fix was
to correct the *documentation* to match the *models* (not the other way
around) — since the deployed scaler/models are what's actually load-bearing
today, and every previously reported metric (9.85% MAPE, 0.754 Macro-F1,
0.507 ROC-AUC) was measured against them and must stay valid.
`models/feature_list.txt` was regenerated from
`baseline_scaler.feature_names_in_` (the authoritative record of what the
deployed models actually expect), and a comment was added directly in
`features.py` warning that changing the engineered columns requires
re-running `train_baselines.py` and `train_advanced.py` immediately
afterward, or this exact drift will recur. No existing model was
retrained for this fix, so **no previously reported metric changed.**

## Problem 4 — scikit-learn version mismatch across saved models

**Problem:** loading every `.joblib` file surfaced `InconsistentVersionWarning`
(models saved under scikit-learn 1.9.0, environment running 1.8.0), and
one file — `models/congestion_hgb_final.joblib`, trained during the prior
Step 11 pass — failed to load outright with `No module named '_loss'`, an
internal scikit-learn module path that changed between versions.

**Cause:** models were trained across sessions using different installed
scikit-learn versions.

**Fix:** installed scikit-learn 1.9.0 (matching the Step 1–10 models, the
majority of the project) and retrained only the two Step 11 models under
it — `congestion_hgb_final.joblib` and `risk_logreg_final.joblib` — since
those were the only ones on the mismatched version. `requirements.txt` was
pinned to the exact verified versions (`pandas==3.0.2`, `numpy==2.4.4`,
`scikit-learn==1.9.0`, `joblib==1.5.3`) so a fresh `pip install -r
requirements.txt` reproduces an environment every saved model actually
loads under.

**Result verification:** Macro-F1 0.7693 and ROC-AUC 0.6271 after
retraining — matching the previously reported 0.769 / 0.627 to three
decimal places. The fix changed which scikit-learn version fit the model,
not the model's behavior or the reported metric.

## Verification performed

- Every `.joblib` file in `models/` round-tripped through `joblib.load`
  with zero warnings and zero errors (except the gradient-descent model
  when loaded from a working directory that doesn't have `src/` on
  `sys.path` — expected, since it's an importable module, not a bug).
- `streamlit run dashboard/app.py` launched successfully from the project
  root and served HTTP 200.
- Every dashboard page's underlying data-loading, feature-engineering,
  and prediction logic was executed directly (not just read) against the
  real data and real models: volume/congestion/risk prediction, the
  model-performance JSON/CSV reads, feature importance (including timing
  the permutation-importance computation for the congestion model, ~7s
  for a 1,500-row sample), and all four data-visualization aggregations.
- No metric, model file, or evaluation output was hand-edited. Every
  number in this report and in the dashboard comes from re-running the
  actual code.

## Files changed

```
dashboard/app.py                      rewritten — real model files, safe loading
README.md                             rewritten — accurate architecture/execution order
requirements.txt                      pinned to verified-working versions
src/features.py                       added sync warning comment (no logic change)
src/train_baselines.py                NumpyGradientDescent moved to its own module
src/numpy_gradient_descent.py         new — extracted class
models/feature_list.txt               corrected to match the deployed scaler/models
models/volume_numpy_gradient_descent.joblib   re-saved (same data/params, now loadable externally)
models/congestion_hgb_final.joblib            retrained under scikit-learn 1.9.0 (same result)
models/congestion_hgb_final_features.joblib   re-saved alongside it
models/risk_logreg_final.joblib               retrained under scikit-learn 1.9.0 (same result)
models/step11_improved_evaluation.json        regenerated (same numbers, 3+ decimal match)
reports/step11_project_fix_report.md          this file
```

Everything else — raw/interim/processed data, Step 1–10 models and
reports, all figures, `src/pipeline.py` and `src/train.py` (kept as
documented legacy, not deleted) — is untouched.
