# Travel-time regression — model selection & test result

## Validation scoreboard (chronological split, selection only)

| model | MAE | RMSE | MAPE | R2 |
|---|---|---|---|---|
| Linear Regression | 1.1639023135646753 | 1.770614391885891 | 40.80003659957288 | 0.4396843023524646 |
| Decision Tree | 0.49939141189469055 | 1.1941588814858626 | 11.240790269287606 | 0.7451356825212958 |
| Random Forest | 0.439161565635638 | 1.0961501513492702 | 9.432759253541256 | 0.7852540874942889 |

**Selected model: Random Forest** (lowest validation RMSE).

## Untouched final test window

| Metric | Value |
|---|---:|
| MAE | 0.446 |
| RMSE | 1.096 |
| MAPE | 9.502 |
| R2 | 0.819 |

## 90% prediction interval (split conformal)

Half-width: **±0.99 minutes**. Empirical coverage on the untouched test window: **89.6%** (nominal target: 90%).
