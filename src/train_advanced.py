"""Step 8: time-aware XGBoost and SVM candidates; reports validation only."""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception as exc:
    XGBOOST_AVAILABLE = False
    XGBOOST_ERROR = str(exc).strip().splitlines()[0]
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, f1_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/processed/flowcast_features.csv'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'
def chronological_split(d):
    ts=np.sort(d.timestamp.unique()); a,b=ts[int(.7*len(ts))-1],ts[int(.85*len(ts))-1]
    return d[d.timestamp<=a],d[(d.timestamp>a)&(d.timestamp<=b)],d[d.timestamp>b],str(a),str(b)
def sample_time_ordered(d,max_rows):
    """Evenly sample chronological training rows for kernel SVM feasibility."""
    if len(d)<=max_rows:return d
    return d.iloc[np.linspace(0,len(d)-1,max_rows,dtype=int)]
def run():
    d=pd.read_csv(DATA,parse_dates=['timestamp']); f=(MODELS/'feature_list.txt').read_text().splitlines(); tr,va,te,train_end,val_end=chronological_split(d)
    scaler=StandardScaler().fit(tr[f]); Xtr=scaler.transform(tr[f]); Xva=scaler.transform(va[f])
    # Small chronological CV records the tuning method without touching validation/test.
    cv=TimeSeriesSplit(n_splits=3); cv_scores=[]
    for depth,rate in ([(6,.08),(8,.06)] if XGBOOST_AVAILABLE else []):
        fold=[]
        for ix,iv in cv.split(Xtr):
            m=XGBRegressor(n_estimators=220,max_depth=depth,learning_rate=rate,subsample=.85,colsample_bytree=.85,n_jobs=4,random_state=42)
            m.fit(Xtr[ix],tr.target_volume_next.iloc[ix]); fold.append(mean_absolute_percentage_error(tr.target_volume_next.iloc[iv],m.predict(Xtr[iv]))*100)
        cv_scores.append({'model':'xgboost_volume','max_depth':depth,'learning_rate':rate,'mean_cv_mape':float(np.mean(fold))})
    if XGBOOST_AVAILABLE:
        best=min(cv_scores,key=lambda x:x['mean_cv_mape'])
        xgb_vol=XGBRegressor(n_estimators=300,max_depth=best['max_depth'],learning_rate=best['learning_rate'],subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=42).fit(Xtr,tr.target_volume_next)
    svr_train=sample_time_ordered(tr,5000); svr_scaler=StandardScaler().fit(svr_train[f]); Xs=svr_scaler.transform(svr_train[f]); svr=SVR(C=20,epsilon=.08,gamma='scale').fit(Xs,svr_train.target_volume_next)
    if XGBOOST_AVAILABLE:
        # Current xgboost requires integer-encoded class labels for multi:softprob
        # (older versions accepted raw strings via an internal LabelEncoder that
        # was removed). Encode/decode locally so every other model in this script
        # keeps using the original string labels untouched.
        congestion_encoder=LabelEncoder().fit(tr.target_congestion_next)
        xgb_con=XGBClassifier(n_estimators=260,max_depth=8,learning_rate=.07,subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=42,objective='multi:softprob',eval_metric='mlogloss').fit(Xtr,congestion_encoder.transform(tr.target_congestion_next))
    svc_train=sample_time_ordered(tr,5000); svc_scaler=StandardScaler().fit(svc_train[f]); svc=SVC(C=12,gamma='scale',kernel='rbf',class_weight='balanced',probability=False,random_state=42).fit(svc_scaler.transform(svc_train[f]),svc_train.target_congestion_next)
    positives=tr.target_accident_risk_next.sum(); neg=len(tr)-positives; weight=neg/max(positives,1)
    if XGBOOST_AVAILABLE:
        xgb_risk=XGBClassifier(n_estimators=260,max_depth=6,learning_rate=.06,subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=42,scale_pos_weight=weight,eval_metric='auc').fit(Xtr,tr.target_accident_risk_next)
    risk_train=sample_time_ordered(tr,5000); risk_scaler=StandardScaler().fit(risk_train[f]); risk_svc=SVC(C=8,gamma='scale',kernel='rbf',class_weight='balanced',probability=False,random_state=42).fit(risk_scaler.transform(risk_train[f]),risk_train.target_accident_risk_next)
    def vol(model,x):
        p=model.predict(x);return {'MAPE':mean_absolute_percentage_error(va.target_volume_next,p)*100,'RMSE':mean_squared_error(va.target_volume_next,p)**.5}
    scores=[{'task':'volume','model':'SVM (RBF SVR)',**vol(svr,svr_scaler.transform(va[f]))},
            {'task':'congestion','model':'SVM (RBF SVC)','Macro-F1':f1_score(va.target_congestion_next,svc.predict(svc_scaler.transform(va[f])),average='macro')},
            {'task':'accident risk','model':'SVM (RBF SVC)','ROC-AUC':roc_auc_score(va.target_accident_risk_next,risk_svc.decision_function(risk_scaler.transform(va[f])))}]
    if XGBOOST_AVAILABLE:
        xgb_con_pred=congestion_encoder.inverse_transform(xgb_con.predict(Xva))
        scores += [{'task':'volume','model':'XGBoost',**vol(xgb_vol,Xva)}, {'task':'congestion','model':'XGBoost','Macro-F1':f1_score(va.target_congestion_next,xgb_con_pred,average='macro')}, {'task':'accident risk','model':'XGBoost','ROC-AUC':roc_auc_score(va.target_accident_risk_next,xgb_risk.predict_proba(Xva)[:,1])}]
    pd.DataFrame(scores).to_csv(REPORTS/'advanced_validation_scoreboard.csv',index=False); pd.DataFrame(cv_scores).to_csv(REPORTS/'xgboost_time_cv.csv',index=False)
    persisted={'svr_volume':svr,'svc_congestion':svc,'svc_risk':risk_svc}
    if XGBOOST_AVAILABLE: persisted.update({'xgb_volume':xgb_vol,'xgb_congestion':xgb_con,'xgb_risk':xgb_risk})
    for n,m in persisted.items():joblib.dump(m,MODELS/f'{n}.joblib')
    for n,s in {'advanced_scaler':scaler,'svr_scaler':svr_scaler,'svc_scaler':svc_scaler,'risk_svc_scaler':risk_scaler}.items():joblib.dump(s,MODELS/f'{n}.joblib')
    if XGBOOST_AVAILABLE: joblib.dump(congestion_encoder,MODELS/'xgb_congestion_label_encoder.joblib')
    card={'split':'Chronological 70% train / 15% validation / 15% untouched test','train_end':train_end,'validation_end':val_end,'xgboost_available':XGBOOST_AVAILABLE,'xgboost_load_error':None if XGBOOST_AVAILABLE else XGBOOST_ERROR,'xgboost_time_cv':cv_scores,'svm_training_rows':{'volume':len(svr_train),'congestion':len(svc_train),'risk':len(risk_train)},'risk_training_positive_rate':float(tr.target_accident_risk_next.mean()),'note':'Validation used only for selection; no test metrics are reported.'}
    (MODELS/'advanced_model_card.json').write_text(json.dumps(card,indent=2)); print(pd.DataFrame(scores).to_string(index=False))
if __name__=='__main__':run()
