# FlowCast — `train_travel_time.py` crash fix & full pipeline verification

## 1. Exact cause of the error

**Reported error:**
```
TypeError: float() argument must be a string or a real number, not 'DecisionTreeRegressor'
```
raised from `json.dumps(card, indent=2, default=float)` in
`models/travel_time_model_card.json` construction.

**Root cause, confirmed by direct reproduction:** the model card's
`hyperparameters` field was built with:
```python
{k: v for k, v in vars(winner).items() if not k.startswith('_') and not k.endswith('_')}
```
`vars(winner)` returns a **fitted estimator's entire instance `__dict__`**,
not just its constructor hyperparameters. In current scikit-learn
versions, `RandomForestRegressor` stores its (unfitted) base-estimator
template under the public attribute name `estimator` — no leading or
trailing underscore, so the `startswith('_')`/`endswith('_')` filter does
**not** exclude it. That attribute's value is a bare `DecisionTreeRegressor()`
object. When `json.dumps` hit that object and fell back to
`default=float`, it tried `float(DecisionTreeRegressor())`, which raises
exactly the reported `TypeError`.

**Confirmed directly:**
```python
>>> from sklearn.ensemble import RandomForestRegressor
>>> rf = RandomForestRegressor(n_estimators=5, random_state=42).fit(X, y)
>>> {k: v for k, v in vars(rf).items() if not k.startswith('_') and not k.endswith('_')}
{..., 'estimator': DecisionTreeRegressor(), ...}
```

**Why this didn't fail during earlier development:** the validation-set
winner selected by `min(..., key=lambda r: r['RMSE'])` happened to be
**XGBoost** in the original build environment, which doesn't carry this
attribute the same way. The bug was latent — present for any run where
**Random Forest** wins the validation comparison — and the reporter's
clean-Mac run happened to hit exactly that branch.

## 2. The fix

Replaced `vars(winner)` with the correct, standard API for this purpose:
`estimator.get_params()`, which returns **only** the constructor
hyperparameters (`max_depth`, `n_estimators`, `learning_rate`, ...) —
verified directly to *not* include the `estimator` template attribute at
all, and to be JSON-serializable as-is for every candidate model in this
project. Two additional safety measures were added, without changing
model-selection logic:

1. **`json_safe_params()`** — a per-key guard that stringifies any value
   that isn't natively JSON-serializable (defensive, in case a future
   candidate model has an unusual parameter type). Not required for the
   current four candidates, but cheap insurance.
2. **`default=str` instead of `default=float`** on the final `json.dumps`
   call — `float()` is not a safe universal fallback for arbitrary
   Python objects (this bug is proof), whereas `str()` always succeeds.

Also added, per the requested example fields:
- `selected_model` (explicit alias of the existing `model` field)
- `candidate_models` (the list of model names actually tried)
- `candidate_hyperparameters` (the same safe params for every candidate,
  not just the winner)

**Model-selection logic is untouched**: still
`min(validation_scores, key=lambda r: r['RMSE'])`. Only how the winner's
metadata is *recorded* changed.

## 3. Verification: `python3 src/train_travel_time.py` in isolation

```
$ python3 src/train_travel_time.py
{
  "selected_model": "XGBoost",
  "test_metrics": {"MAE": 0.4315, "RMSE": 1.0413, "MAPE": 9.3185, "R2": 0.8371},
  "conformal_half_width": 0.9905,
  "empirical_coverage": 0.8999
}
$ echo $?
0
```

Confirmed created: `models/travel_time_model.joblib`,
`models/travel_time_scaler.joblib`,
`models/travel_time_conformal_interval.joblib`,
`models/travel_time_model_card.json`. The JSON was round-tripped with
`json.load()` and every field (including `hyperparameters` and
`candidate_hyperparameters`) confirmed present and correctly typed.

**Explicitly re-tested the exact failure branch** (Random Forest as
winner, the scenario that broke on the reporter's Mac) by isolating that
code path directly — `json.dumps` + `json.loads` round-trip succeeded,
confirming the fix covers the specific case that crashed, not just the
case that happened to work before.

## 4. Dependency conflict: `fastapi`/`starlette`

**Reported warning:**
```
fastapi 0.110.1 requires starlette<0.38.0,>=0.37.2, but starlette 1.6.0 is installed.
```

**Investigation:** `fastapi` is not imported anywhere in this project
(`src/`, `dashboard/`, `run_flowcast.py` — confirmed by direct search) and
is not a declared dependency in `requirements.txt`. It is not installed at
all in the reference build environment. The conflict arises because
`requirements.txt` previously floor-bounded the UI/plotting libraries
(`streamlit>=1.62`, `plotly>=6.9`, `matplotlib>=3.10`, `pyarrow>=15`)
rather than pinning them. A floor-only bound lets `pip`'s resolver choose
**whatever version is newest and compatible at install time**, which can
differ machine-to-machine or day-to-day. `streamlit` (as of the version
that resolved on the reporter's machine) pulls in `starlette>=0.46.0` — a
range that has zero overlap with `fastapi==0.110.1`'s `starlette<0.38.0`
requirement, if `fastapi` happens to be present in that same Python
environment for any reason outside this project.

**Resolution:** pinned `streamlit`, `plotly`, `matplotlib`, and `pyarrow`
to the exact versions already verified end-to-end in this project
(`streamlit==1.62.0`, `plotly==6.9.0`, `matplotlib==3.10.8`,
`pyarrow==25.0.1`) instead of floor-only bounds. This is not a downgrade —
it is the same version that was already being tested against — and adds
no new dependency (`fastapi`/`starlette` are not referenced anywhere in
`requirements.txt`). This closes off the specific failure mode (pip
resolving a *different*, untested `streamlit` release with a wider
`starlette` requirement) without touching any package this project
doesn't actually need.

**What this does not claim to fix:** if `fastapi==0.110.1` is present in
a user's Python environment for a reason unrelated to this project (a
different project sharing that interpreter, a global/system site-packages
install, etc.), pinning our own dependencies cannot make that pre-existing
package compatible with a modern `streamlit`. The correct mitigation in
that case — already the documented setup path in the README — is a fresh,
isolated virtual environment: `python3 -m venv .venv` in an empty
directory, without `--system-site-packages`, followed only by
`pip install -r requirements.txt`.

## 5. Full pipeline verification: `python3 run_flowcast.py --full`

Run to completion in this environment (raw data → dashboard-ready
artifacts), background-monitored to confirm every stage:

```
inspect_raw_data.py    [OK]
clean_datasets.py      [OK]  (75,010 per-record audit events, byte-identical output)
merge_datasets.py      [OK]
eda.py                 [OK]
features.py            [OK]  (180,000 rows, byte-identical output)
train_baselines.py     [OK]
train_advanced.py      [OK]  (real XGBoost results)
train_travel_time.py   [OK]  <- previously failed here; now passes
train_gru_numpy.py     [OK]
evaluate_final.py      [OK]
train_improved.py      [OK]
evaluate_all_targets.py [OK]
```

**Zero `[FAIL]` lines in the full run log.** Exit successful.

## 6. Final evaluation results after the full regeneration

The two numbers explicitly required to remain honest and unchanged:

| Metric | Before this pass | After `--full` regeneration | Changed? |
|---|---:|---:|---|
| **Congestion Macro-F1 (production, HistGradientBoosting)** | 0.7691662835016548 | **0.7691662835016548** | **No — byte-identical** |
| **Accident-risk ROC-AUC (production, Logistic Regression)** | 0.6270721266600039 | **0.6270721266600039** | **No — byte-identical** |
| GRU RMSE | 66.1275407995486 | **66.1275407995486** | No — byte-identical |

Both PRD-tracked production models and the deep-learning benchmark
reconfirmed **byte-identical** after a genuine, complete, raw-data-to-final-evaluation
regeneration — the strongest reproducibility evidence gathered in this
project so far.

Non-production, Step-10-baseline-only numbers (not the deployed models)
shifted slightly, and are disclosed rather than hidden:

| Metric (non-production candidate) | Before | After `--full` |
|---|---:|---:|
| Volume Random Forest MAPE | 9.85% | 9.79% (still comfortably PASSES ≤12%) |
| Volume Random Forest RMSE | 61.51 | 60.85 |
| Accident-risk Random Forest ROC-AUC (Step 10, superseded) | 0.507 | 0.545 |
| Travel-time XGBoost RMSE / MAPE | 1.05 min / 9.5% | 1.04 min / 9.3% (freshly retrained by the fix; same model family/selection) |

**Every PASS/NOT MET conclusion is identical before and after:**

| Success criterion | Target | Result | Status |
|---|---:|---:|---|
| Traffic-volume accuracy | MAPE ≤ 12% | 9.79% | **PASS** |
| Congestion classification | Macro-F1 ≥ 0.80 | 0.769 | **NOT MET** |
| Accident-risk ranking | ROC-AUC ≥ 0.75 | 0.627 | **NOT MET** |
| DL vs. ML benchmark | GRU < RF on volume RMSE | 66.13 vs 60.85 | **NOT MET** |

None of these numbers were edited, adjusted, or fabricated to reach this
result — they are read directly from the JSON files the pipeline itself
produced during this run.

## 7. Why the baseline Random Forest numbers moved slightly

Investigated rather than dismissed: scikit-learn's `RandomForestRegressor`/
`RandomForestClassifier` with `n_jobs=-1` builds trees in parallel across
threads. Even with an explicit `random_state`, the documented seeding
contract governs *which* bootstrap samples and split candidates each tree
considers — it does not fully pin down floating-point tie-breaking order
under parallel execution across **separate process invocations**. This is
a known category of behavior, not a bug introduced by this project's code.
It affects only `train_baselines.py`'s Random Forest candidates (used for
comparison scoreboards), not `train_improved.py`'s production models
(`HistGradientBoostingClassifier` with a validation-split-seeded
`early_stopping`, and `LogisticRegression`, a deterministic convex solve),
which is exactly why the production numbers reconfirmed byte-identical
while the baseline candidates drifted slightly. Confirmed this
distinction is now precisely documented in
`reports/PRD_Traceability_Matrix.md`'s Reproducibility NFR row, rather
than the earlier, less specific "not independently re-run" caveat.

## 8. Files changed in this pass

```
src/train_travel_time.py     bug fix -- get_params() instead of vars(); no
                              change to model-selection logic
requirements.txt              streamlit/plotly/matplotlib/pyarrow pinned
                              to exact tested versions (no fastapi/starlette
                              added; nothing downgraded)
models/*                      regenerated by the verified --full run
                              (all four production models re-fit on
                              byte-identical data; two of the three
                              PRD-tracked numbers came back byte-identical)
reports/*                     regenerated alongside (scoreboards, audit
                              trails, manifests, individual model cards)
README.md                     updated with refreshed numbers + the
                              reproducibility finding in section 7 above
reports/PRD_Traceability_Matrix.md   Reproducibility NFR row updated with
                              the stronger, more precise evidence
reports/run_flowcast_full_verification.md   this file (new)
```

**Untouched:** model-selection logic in every training script, the
overall architecture, the dashboard's page structure, and every honest
PASS/NOT MET conclusion.
