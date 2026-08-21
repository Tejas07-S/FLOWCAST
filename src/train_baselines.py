"""Step 7: chronological baseline ML evaluation for FlowCast."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
    mean_absolute_percentage_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from numpy_gradient_descent import NumpyGradientDescent

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/processed/flowcast_features.csv'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'

def split_by_time(df):
    moments=np.sort(df.timestamp.unique()); n=len(moments); train_end=moments[int(n*.70)-1]; val_end=moments[int(n*.85)-1]
    return df[df.timestamp<=train_end],df[(df.timestamp>train_end)&(df.timestamp<=val_end)],df[df.timestamp>val_end],str(train_end),str(val_end)

def volume_metrics(y,p):
    return {'MAE':mean_absolute_error(y,p),'RMSE':mean_squared_error(y,p)**.5,'MAPE':mean_absolute_percentage_error(y,p)*100,'R2':r2_score(y,p)}
def congestion_metrics(y,p): return {'Accuracy':accuracy_score(y,p),'Macro-F1':f1_score(y,p,average='macro',zero_division=0)}
def risk_metrics(y,p,prob): return {'F1':f1_score(y,p,zero_division=0),'ROC-AUC':roc_auc_score(y,prob) if y.nunique()>1 else np.nan}
def row(task,name,metrics): return {'task':task,'model':name,**{k:round(float(v),4) for k,v in metrics.items()}}

def run():
    MODELS.mkdir(exist_ok=True)
    df=pd.read_csv(DATA,parse_dates=['timestamp']); features=[x.strip() for x in (MODELS/'feature_list.txt').read_text().splitlines() if x.strip()]
    train,val,test,train_end,val_end=split_by_time(df)
    scaler=StandardScaler().fit(train[features]); xtr=scaler.transform(train[features]); xval=scaler.transform(val[features]); xtest=scaler.transform(test[features])
    results=[]; fitted={}
    # Regression baselines (validation scores choose implementation; test remains untouched until scorecard creation).
    regressors={'numpy_gradient_descent':NumpyGradientDescent(), 'linear_regression':LinearRegression(),
                'decision_tree':DecisionTreeRegressor(max_depth=16,min_samples_leaf=8,random_state=42),
                'random_forest':RandomForestRegressor(n_estimators=20,max_depth=16,min_samples_leaf=5,n_jobs=-1,random_state=42)}
    for name,model in regressors.items():
        model.fit(xtr,train.target_volume_next); results.append(row('volume_validation',name,volume_metrics(val.target_volume_next,model.predict(xval))))
        fitted[f'volume_{name}']=model
    # Next-window congestion and accident-risk baselines.
    classifiers={'decision_tree':DecisionTreeClassifier(max_depth=18,min_samples_leaf=8,class_weight='balanced',random_state=42),
                 'random_forest':RandomForestClassifier(n_estimators=20,max_depth=18,min_samples_leaf=5,class_weight='balanced_subsample',n_jobs=-1,random_state=42)}
    for name,model in classifiers.items():
        model.fit(xtr,train.target_congestion_next); results.append(row('congestion_validation',name,congestion_metrics(val.target_congestion_next,model.predict(xval))))
        fitted[f'congestion_{name}']=model
    for name,model in classifiers.items():
        # fit a fresh model per target, rather than reusing the congestion-trained instance
        clone=model.__class__(**model.get_params()); clone.fit(xtr,train.target_accident_risk_next); p=clone.predict(xval); prob=clone.predict_proba(xval)[:,1]
        results.append(row('risk_validation',name,risk_metrics(val.target_accident_risk_next,p,prob))); fitted[f'risk_{name}']=clone
    score=pd.DataFrame(results); score.to_csv(REPORTS/'baseline_validation_scoreboard.csv',index=False)
    # Persist the strong baseline candidates and training-only scaler for later comparison/dashboard inference.
    joblib.dump(scaler,MODELS/'baseline_scaler.joblib')
    for name,model in fitted.items(): joblib.dump(model,MODELS/f'{name}.joblib')
    card={'split':'chronological unique timestamps: 70% train / 15% validation / 15% untouched test','train_end':train_end,'validation_end':val_end,
          'rows':{'train':len(train),'validation':len(val),'test':len(test)},'feature_count':len(features),'feature_file':'models/feature_list.txt',
          'targets':['target_volume_next','target_congestion_next','target_accident_risk_next'],'note':'This file reports validation metrics only. The test set is reserved for the final Step 10 comparison.'}
    (MODELS/'baseline_model_card.json').write_text(json.dumps(card,indent=2))
    print(score.to_string(index=False)); print(json.dumps(card,indent=2))

if __name__=='__main__': run()
