# FlowCast Step 7 — baseline model results

## Evaluation protocol

The feature data is split strictly by time: 70% training (through 16 April 2025), 15% validation (to 9 May 2025), and a final 15% test period held untouched for Step 10. All scaling is fit on training data only.

## Validation scoreboard

| Task | Best baseline | Result | Target | Status |
|---|---|---:|---:|---|
| Next-window traffic volume | Random Forest | MAPE 9.93%, RMSE 60.94 | MAPE ≤ 12% | Meets target |
| Next-window congestion | Random Forest | Macro-F1 0.747 | Macro-F1 ≥ 0.80 | Not yet met |
| Next-window accident risk | Random Forest | ROC-AUC 0.531 | ROC-AUC ≥ 0.75 | Not yet met |

## Baseline interpretation

- The NumPy gradient-descent implementation is included to demonstrate the mathematics; its MAPE is 14.21%.
- Random Forest is the strongest volume baseline and is currently the benchmark that XGBoost and the sequence model must beat on RMSE.
- Congestion classification needs stronger modelling and class-aware tuning.
- Accident risk is difficult because incidents are rare. The low ROC-AUC is reported honestly; Step 8 will use scaling, class-aware methods, SVM and XGBoost before any claim against the target.

The held-out test period has not been used for model selection or target claims.
