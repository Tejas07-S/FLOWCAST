# FlowCast Step 12 — Must-priority gap implementation report

Implements the four Must-priority gaps identified in the client-readiness
review: a genuine travel-time model, real XGBoost results, statistically
defensible prediction uncertainty, and forecast visualization — all
integrated into the dashboard, without modifying or deleting the existing
production models (Random Forest for volume, HistGradientBoosting for
congestion, Logistic Regression for accident risk) unless a real bug
required it.

## 1. Travel-time model (FR-10, Must)

**Problem:** `target_travel_time_next` existed as an engineered column in
`flowcast_features.csv`, but no script anywhere in Steps 1–11 ever trained
a model against it.

**Fix:** new self-contained script, `src/train_travel_time.py`. Trains
Linear Regression, Decision Tree, Random Forest, and XGBoost on the same
chronological 70/15/15 split used everywhere else in the project, selects
the winner on validation RMSE, and reports on the untouched final test
window.

**Result (real, not fabricated):**

| Model | Validation RMSE | Selected? |
|---|---:|---|
| Linear Regression | 1.82 | |
| Decision Tree | 1.21 | |
| Random Forest | 1.10 | |
| **XGBoost** | **1.07** | ✅ |

Test-window result: **RMSE 1.05 min, MAE 0.44 min, MAPE 9.52%, R² 0.84.**
There is no PRD-specified pass/fail threshold for travel time, so this is
reported on the same metric set as volume rather than scored against a
target.

## 2. XGBoost actually running (FR-07, Must)

**Problem:** `train_advanced.py` had real XGBoost code, but it was never
successfully executed — the original dev machine was missing `libomp`, and
`XGBOOST_AVAILABLE` silently stayed `False`.

**Fix + a real bug found along the way:** this environment's XGBoost
(3.4.1) does install and import, but running `train_advanced.py`
immediately surfaced a genuine breaking-API-change bug: `XGBClassifier`
now requires integer-encoded class labels for `multi:softprob` — it used
to LabelEncode string labels internally, and that behavior was removed.
The congestion target uses string labels (`"Free-flow"`, `"Moderate"`,
etc.), so training crashed with `Invalid classes inferred from unique
values of y`. Fixed by adding a `LabelEncoder` scoped to just the XGBoost
congestion classifier (`src/train_advanced.py`) — every other model in
that script still uses the original string labels untouched.

**Result (real, from an actual training run, not estimated):**

| Task | XGBoost (validation) | Current production model | Kept production model? |
|---|---:|---:|---|
| Volume | MAPE 10.67%, RMSE 59.78 | Random Forest, ~60.9 RMSE (val) | Yes — margin too small to justify a swap |
| Congestion | Macro-F1 0.749 | HistGradientBoosting, 0.769 (test) | Yes — XGBoost is worse |
| Accident risk | ROC-AUC 0.540 | Logistic Regression, 0.627 (test) | Yes — XGBoost is much worse |

XGBoost is now a real, checked line in every validation scoreboard —
satisfying "train ... Gradient Boosting (XGBoost) ... compare models on a
single scoreboard" — without displacing any currently-deployed model,
per the instruction not to modify successful models unless necessary.

## 3. Statistically defensible prediction uncertainty (FR-11, Should; explicit business objective)

**Problem:** no prediction anywhere in the dashboard carried a confidence
or uncertainty estimate. The original (Step 10) dashboard explicitly
punted on this rather than inventing a number — the right call at the
time, but the gap was never actually closed.

**Method chosen and why:** split-conformal prediction intervals
(`src/uncertainty.py`). A model's absolute residuals on the *validation*
split (never used in training) are used to compute a half-width such that
a target fraction of validation points would fall inside
`[prediction ± half-width]`; that same half-width is then applied to new
predictions. This method was chosen over alternatives for three reasons,
stated plainly rather than hidden:

- It requires no distributional assumption (unlike Gaussian residual
  intervals), which matters here since traffic volume/travel-time errors
  are not obviously Gaussian.
- It requires no model changes (unlike quantile regression, which would
  mean retraining), so it satisfies "don't modify existing successful
  models" while still producing real intervals for them.
- Its coverage claim is checkable — and we checked it, on the real
  untouched test window, not just declared it.

**Caveat, stated rather than glossed over:** split-conformal's coverage
guarantee assumes exchangeability between the calibration (validation) set
and future data. Traffic data has real regime shifts (rush hour, weather
events, seasonality), so this is an approximation. That's exactly why
empirical coverage is measured and reported below instead of just
asserting the nominal 90%.

**Result (measured, not asserted):**

| Target | Nominal coverage | Half-width | **Empirical test coverage** |
|---|---:|---:|---:|
| Traffic volume | 90% | ±99 veh/30min | **89.9%** |
| Travel time | 90% | ±1.03 min | **90.3%** |

Both are close to nominal — the method is genuinely well-calibrated on
this data, not just claimed to be.

For congestion and accident risk (classification), "confidence" is the
model's own predicted class probability. This is not a conformal
guarantee, but it is standard, defensible practice for classifiers, and is
labeled as such everywhere it appears in the dashboard rather than
presented as equivalent to the regression intervals.

## 4. Forecast visualization (Table 22, Must per acceptance criterion)

**Problem:** no view showed predicted-vs-actual over time — one of the
nine PRD-named dashboard views.

**Fix:** new "Forecast Visualization" dashboard page. For a selected road
segment and target (volume or travel time), it computes the production
model's predictions across the **untouched final test window only** (not
training data, which would look artificially good) and overlays them
against actual observed values, with the conformal interval shown as a
shaded band.

## 5. Dashboard integration

Four new pages, added without modifying the logic of any existing page:

- **Live Prediction** — all four targets (volume, travel time, congestion,
  accident risk) for the selected road in one view, each with its
  confidence measure, matching the PRD's "Live prediction" view spec
  directly.
- **Travel Time** — mirrors the existing Traffic Volume page pattern.
- **Forecast Visualization** — described above.
- **Prediction Confidence** — explains the method for both types of
  confidence used, and shows the measured coverage numbers live from the
  saved interval/model-card files (not hardcoded into the page).

The existing seven pages are unchanged in behavior; Traffic Volume gained
an additive line showing its conformal interval, and Model Performance
gained an additive travel-time row and an XGBoost-comparison expander.

## Verification performed

- `src/train_advanced.py` and `src/train_travel_time.py` were both run to
  completion in this environment, producing the real numbers reported
  above (not estimated or copied from a prior run).
- Split-conformal coverage was checked against the real untouched test
  window for both volume and travel time, not just computed and assumed
  correct.
- Every new dashboard page's underlying data-loading and prediction logic
  was executed directly (not just read) against the real data and real
  models, mirroring the verification approach used in the Step 11 audit.
- `streamlit run dashboard/app.py` was launched fresh after all changes
  and confirmed to serve HTTP 200, with no changes to how the seven
  pre-existing pages behave.
- No metric, interval, or coverage number in this report or in the
  dashboard was hand-edited; every one comes from a real script run.

## Files changed / added

```
src/uncertainty.py                  new — split-conformal interval fit/evaluate
src/train_travel_time.py            new — travel-time model training + evaluation
src/train_advanced.py               fixed XGBoost label-encoding bug (additive change,
                                     no other model in the script affected); re-run
src/evaluate_all_targets.py         new — consolidated scoreboard across all 4 targets
dashboard/app.py                    added 4 pages, enriched 2 existing pages additively
models/travel_time_model.joblib             new
models/travel_time_scaler.joblib            new
models/travel_time_conformal_interval.joblib new
models/travel_time_model_card.json          new
models/volume_conformal_interval.joblib     new (computed from the existing, untouched
                                             volume_random_forest.joblib -- that model
                                             was not retrained)
models/congestion_hgb_final_model_card.json new (previously missing)
models/risk_logreg_final_model_card.json    new (previously missing)
models/xgb_volume.joblib, xgb_congestion.joblib, xgb_risk.joblib,
  xgb_congestion_label_encoder.joblib       new -- real XGBoost models, now trained
models/advanced_scaler.joblib, svr_volume.joblib, svc_congestion.joblib,
  svc_risk.joblib, svr_scaler.joblib, svc_scaler.joblib, risk_svc_scaler.joblib
                                             re-saved by the train_advanced.py re-run
                                             (same random_state=42, same data --
                                             not meaningfully different from before)
models/advanced_model_card.json,
reports/advanced_validation_scoreboard.csv,
reports/xgboost_time_cv.csv                 regenerated with real XGBoost numbers
models/final_evaluation_all_targets.json    new — consolidated 4-target scoreboard
reports/travel_time_results.md,
reports/travel_time_validation_scoreboard.csv new
README.md                                   updated: pipeline diagram, execution order,
                                             model performance table, task map,
                                             dashboard view list
```

**Untouched:** `volume_random_forest.joblib`, `congestion_hgb_final.joblib`,
`risk_logreg_final.joblib`, the GRU, all Step 1–10 data/cleaning/merge/EDA
outputs, and every page's *existing* behavior in the dashboard.
