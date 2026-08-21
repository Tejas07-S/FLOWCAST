# FlowCast Step 8 — XGBoost and SVM results

## Protocol

All results are validation-only under the unchanged chronological 70% / 15% / 15% split. For computationally practical RBF-kernel SVM fitting, each SVM was trained on a time-ordered, evenly sampled subset of 5,000 training records; validation used all 27,000 validation records. This is recorded as a modelling constraint, not hidden.

## SVM validation results

| Task | SVM result | Random Forest baseline | Outcome |
|---|---:|---:|---|
| Volume | MAPE 13.35%, RMSE 79.88 | MAPE 9.93%, RMSE 60.94 | Random Forest remains better |
| Congestion | Macro-F1 0.692 | Macro-F1 0.747 | Random Forest remains better |
| Accident risk | ROC-AUC 0.512 | ROC-AUC 0.531 | Random Forest remains better |

## XGBoost environment status

The XGBoost Python package is installed and the implementation is in `src/train_advanced.py`, but it cannot load on this Mac because its native library requires the system OpenMP runtime (`libomp.dylib`). The project records this status in `models/advanced_model_card.json` and reports no XGBoost metric. To run it locally, install OpenMP (for example, `brew install libomp`) and rerun the script.

## Decision

No model is promoted on Step 8 validation. Random Forest remains the selected classical volume baseline. The congestion and accident-risk acceptance targets remain unmet, so later work must focus on feature/threshold improvements and the sequence model rather than claiming success prematurely.
