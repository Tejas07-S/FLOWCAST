# FlowCast Step 9 — GRU sequence forecaster

The GRU is implemented in `src/train_gru_numpy.py` using NumPy, with explicit gate equations, backpropagation through time and Adam optimisation. It uses the previous 12 30-minute observations for each road segment and predicts next-window volume.

## Validation result

| Model | MAPE | RMSE | Random Forest RMSE | Outcome |
|---|---:|---:|---:|---|
| NumPy GRU | 11.07% | 62.84 | 60.94 | Does not yet beat the classical benchmark |

The GRU completed 27 epochs with early stopping and trained on 50,000 chronologically selected sequences. It uses 12 historical 30-minute windows and 11 input features (traffic, speed, occupancy, weather, signal timing, capacity and calendar conditions). Its validation MAPE meets the 12% volume target, but the PRD requirement is more stringent: deep learning must beat the best classical model on RMSE. It did not do so here.

The untouched test period remains reserved for Step 10. The lack of promotion is reported deliberately: the model may need hyperparameter tuning, more sequence features, longer history, or a trained library implementation on a workstation with sufficient deep-learning runtime capacity.
