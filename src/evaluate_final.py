"""Step 10: one-time final evaluation on the chronological untouched test period."""
from pathlib import Path
import json, joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (mean_absolute_error,mean_absolute_percentage_error,mean_squared_error,r2_score,
    f1_score,precision_score,recall_score,roc_auc_score,confusion_matrix)
from train_gru_numpy import GRURegressor, sequences, INPUTS

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data/processed/flowcast_features.csv'; M=ROOT/'models'; R=ROOT/'reports'; F=R/'figures'
def run():
    F.mkdir(exist_ok=True); d=pd.read_csv(D,parse_dates=['timestamp']); ts=np.sort(d.timestamp.unique()); train_end=ts[int(.7*len(ts))-1]; val_end=ts[int(.85*len(ts))-1]
    test=d[d.timestamp>val_end].copy(); scaler=joblib.load(M/'baseline_scaler.joblib'); features=list(scaler.feature_names_in_); x=scaler.transform(test[features])
    vrf=joblib.load(M/'volume_random_forest.joblib'); crf=joblib.load(M/'congestion_random_forest.joblib'); rrf=joblib.load(M/'risk_random_forest.joblib')
    pv=vrf.predict(x); pc=crf.predict(x); pr=rrf.predict_proba(x)[:,1]
    # Restore GRU parameters and construct the same per-road sequence representation; retain only final-test sequence endpoints.
    z=np.load(M/'gru_numpy_volume.npz',allow_pickle=True); model=GRURegressor(len(INPUTS)); model.p={k:z[k] for k in model.p}; mu=z['input_mean']; sd=z['input_std']; ym=float(z['target_mean']); ys=float(z['target_std'])
    sx,sy,st=sequences(d,mu,sd); mask=st>np.datetime64(val_end); gp=model.predict(sx[mask])*ys+ym
    volume_rows=[{'model':'Random Forest','MAE':mean_absolute_error(test.target_volume_next,pv),'RMSE':mean_squared_error(test.target_volume_next,pv)**.5,'MAPE':mean_absolute_percentage_error(test.target_volume_next,pv)*100,'R2':r2_score(test.target_volume_next,pv)},
                 {'model':'NumPy GRU','MAE':mean_absolute_error(sy[mask],gp),'RMSE':mean_squared_error(sy[mask],gp)**.5,'MAPE':mean_absolute_percentage_error(sy[mask],gp)*100,'R2':r2_score(sy[mask],gp)}]
    con={'model':'Random Forest','Accuracy':(pc==test.target_congestion_next).mean(),'Macro-F1':f1_score(test.target_congestion_next,pc,average='macro'),'Precision macro':precision_score(test.target_congestion_next,pc,average='macro',zero_division=0),'Recall macro':recall_score(test.target_congestion_next,pc,average='macro',zero_division=0)}
    risk={'model':'Random Forest','ROC-AUC':roc_auc_score(test.target_accident_risk_next,pr),'F1@0.5':f1_score(test.target_accident_risk_next,pr>=.5,zero_division=0),'Recall@0.5':recall_score(test.target_accident_risk_next,pr>=.5,zero_division=0),'Positive rate':test.target_accident_risk_next.mean()}
    pd.DataFrame(volume_rows).round(4).to_csv(R/'final_volume_test_scoreboard.csv',index=False); pd.DataFrame([con]).round(4).to_csv(R/'final_congestion_test_scoreboard.csv',index=False); pd.DataFrame([risk]).round(4).to_csv(R/'final_risk_test_scoreboard.csv',index=False)
    # Operational visual: average forecast vs actual through the held-out timeline.
    pframe=test[['timestamp','target_volume_next']].copy();pframe['rf_prediction']=pv; hourly=pframe.groupby('timestamp',as_index=False).mean()
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(hourly.timestamp,hourly.target_volume_next,label='Observed',color='#0b3d91'); ax.plot(hourly.timestamp,hourly.rf_prediction,label='Random Forest forecast',color='#e76f51');ax.set(title='Held-out test: corridor mean volume forecast',xlabel='Forecast timestamp',ylabel='Vehicles / 30 min');ax.legend();fig.autofmt_xdate();fig.tight_layout();fig.savefig(F/'08_final_volume_forecast.png',dpi=160);plt.close(fig)
    labels=['Free-flow','Moderate','Heavy','Severe']; cm=confusion_matrix(test.target_congestion_next,pc,labels=labels); fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(cm,cmap='Blues');fig.colorbar(im,ax=ax);ax.set(xticks=range(4),xticklabels=labels,yticks=range(4),yticklabels=labels,xlabel='Predicted',ylabel='Actual',title='Held-out congestion confusion matrix');plt.setp(ax.get_xticklabels(),rotation=30,ha='right');
    for i in range(4):
      for j in range(4):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(F/'09_congestion_confusion_matrix.png',dpi=160);plt.close(fig)
    result={'test_window':{'start':str(test.timestamp.min()),'end':str(test.timestamp.max()),'rows':len(test),'status':'untouched before this evaluation'},'volume':volume_rows,'congestion':con,'accident_risk':risk,'acceptance':{'volume_mape_le_12':volume_rows[0]['MAPE']<=12,'congestion_macro_f1_ge_080':con['Macro-F1']>=.80,'risk_auc_ge_075':risk['ROC-AUC']>=.75,'gru_beats_classical_rmse':volume_rows[1]['RMSE']<volume_rows[0]['RMSE']}}
    (M/'final_evaluation.json').write_text(json.dumps(result,indent=2));
    report=f'''# FlowCast Step 10 — final held-out test evaluation

## Protocol

The test period is **{test.timestamp.min():%d %b %Y %H:%M} to {test.timestamp.max():%d %b %Y %H:%M}**, containing **{len(test):,}** forecast records. It was held out during model selection and evaluated once in this step.

## Results

| Requirement | Test result | Status |
|---|---:|---|
| Traffic-volume MAPE ≤ 12% | Random Forest MAPE **{volume_rows[0]['MAPE']:.2f}%** | {'Pass' if result['acceptance']['volume_mape_le_12'] else 'Not met'} |
| Congestion Macro-F1 ≥ 0.80 | **{con['Macro-F1']:.3f}** | {'Pass' if result['acceptance']['congestion_macro_f1_ge_080'] else 'Not met'} |
| Accident-risk ROC-AUC ≥ 0.75 | **{risk['ROC-AUC']:.3f}** | {'Pass' if result['acceptance']['risk_auc_ge_075'] else 'Not met'} |
| GRU beats best classical volume RMSE | GRU **{volume_rows[1]['RMSE']:.2f}**, RF **{volume_rows[0]['RMSE']:.2f}** | {'Pass' if result['acceptance']['gru_beats_classical_rmse'] else 'Not met'} |

Random Forest remains the selected production candidate for next-window traffic volume because it has the lower held-out RMSE. The congestion and accident-risk targets are not met on this data/model version and must be presented as outstanding work, not a success claim.
'''
    (R/'final_evaluation.md').write_text(report); print(json.dumps(result,indent=2))
if __name__=='__main__':run()
