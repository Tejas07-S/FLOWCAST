# FlowCast Step 10 — final held-out test evaluation

## Protocol

The test period is **09 May 2025 11:30 to 31 May 2025 23:00**, containing **27,000** forecast records. It was held out during model selection and evaluated once in this step.

## Results

| Requirement | Test result | Status |
|---|---:|---|
| Traffic-volume MAPE ≤ 12% | Random Forest MAPE **9.79%** | Pass |
| Congestion Macro-F1 ≥ 0.80 | **0.756** | Not met |
| Accident-risk ROC-AUC ≥ 0.75 | **0.536** | Not met |
| GRU beats best classical volume RMSE | GRU **66.13**, RF **60.83** | Not met |

Random Forest remains the selected production candidate for next-window traffic volume because it has the lower held-out RMSE. The congestion and accident-risk targets are not met on this data/model version and must be presented as outstanding work, not a success claim.
