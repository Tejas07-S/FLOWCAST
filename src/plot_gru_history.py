"""Create the Step 9 training/validation learning-curve figure."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
R=Path(__file__).resolve().parents[1]
d=pd.read_csv(R/'reports/gru_training_history.csv')
fig,ax=plt.subplots(figsize=(8,4)); ax.plot(d.epoch,d.validation_rmse,marker='o',label='GRU validation RMSE'); ax.axhline(60.9376,color='#e76f51',linestyle='--',label='Random Forest validation RMSE'); ax.set(xlabel='Epoch',ylabel='RMSE (vehicles / 30 min)',title='NumPy GRU learning curve'); ax.legend(); fig.tight_layout(); fig.savefig(R/'reports/figures/07_gru_learning_curve.png',dpi=160); print('Saved GRU learning curve')
