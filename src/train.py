"""M5 classical models with chronological holdout; run after pipeline.py."""
from pathlib import Path
import json, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, f1_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]; data=pd.read_csv(ROOT/'data/processed/flowcast_processed.csv', parse_dates=['timestamp'])
FEATURES=['hour_sin','hour_cos','day_of_week','weekend','peak_period','traffic_volume_lag_1','traffic_volume_lag_2','traffic_volume_rolling_4','avg_speed_lag_1','avg_speed_lag_2','avg_speed_rolling_4','road_capacity','signal_timing','temperature','rainfall','visibility','rain_flag','low_visibility_flag','public_holiday','event_flag','roadwork_flag']
data[FEATURES]=data[FEATURES].fillna(0); cut=int(len(data)*.8); train,test=data.iloc[:cut],data.iloc[cut:]
volume=RandomForestRegressor(n_estimators=120,max_depth=18,n_jobs=-1,random_state=42).fit(train[FEATURES],train.traffic_volume)
risk=RandomForestClassifier(n_estimators=120,class_weight='balanced',n_jobs=-1,random_state=42).fit(train[FEATURES],train.accident_risk)
pred=volume.predict(test[FEATURES]); prob=risk.predict_proba(test[FEATURES])[:,1]
metrics={'test_start':str(test.timestamp.min()),'test_end':str(test.timestamp.max()),'volume_mae':round(float(mean_absolute_error(test.traffic_volume,pred)),2),'volume_rmse':round(float(mean_squared_error(test.traffic_volume,pred)**.5),2),'volume_r2':round(float(r2_score(test.traffic_volume,pred)),3),'accident_risk_f1':round(float(f1_score(test.accident_risk,prob>=.5,zero_division=0)),3),'accident_risk_auc':round(float(roc_auc_score(test.accident_risk,prob)) if test.accident_risk.nunique()>1 else None,3),'features':FEATURES}
(ROOT/'models').mkdir(exist_ok=True); joblib.dump(volume,ROOT/'models/volume_rf.joblib'); joblib.dump(risk,ROOT/'models/risk_rf.joblib'); (ROOT/'models/model_card.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
