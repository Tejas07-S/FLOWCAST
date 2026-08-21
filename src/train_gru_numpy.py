"""Step 9: a GRU volume forecaster implemented and trained from scratch in NumPy."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/processed/flowcast_features.csv'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'
INPUTS=['traffic_volume','avg_speed','occupancy','rainfall','visibility','temperature','signal_timing','road_capacity','public_holiday','event_flag','roadwork_flag']

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
class GRURegressor:
    """Single-layer GRU + linear head, with explicit BPTT and Adam updates."""
    def __init__(self, features, hidden=20, seed=42):
        rng=np.random.default_rng(seed); self.h=hidden; self.t=0
        self.p={}
        for gate in ['z','r','n']:
            self.p['W'+gate]=rng.normal(0,.12,(features,hidden)); self.p['U'+gate]=rng.normal(0,.12,(hidden,hidden)); self.p['b'+gate]=np.zeros(hidden)
        self.p['Wy']=rng.normal(0,.12,(hidden,1)); self.p['by']=np.zeros(1)
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}; self.v={k:np.zeros_like(v) for k,v in self.p.items()}
    def forward(self,x):
        batch,steps,_=x.shape; h=np.zeros((batch,self.h)); cache=[]
        for i in range(steps):
            xi=x[:,i]; hp=h; z=sigmoid(xi@self.p['Wz']+hp@self.p['Uz']+self.p['bz']); r=sigmoid(xi@self.p['Wr']+hp@self.p['Ur']+self.p['br']); n=np.tanh(xi@self.p['Wn']+(r*hp)@self.p['Un']+self.p['bn']); h=(1-z)*n+z*hp
            cache.append((xi,hp,z,r,n,h))
        return h@self.p['Wy']+self.p['by'],cache
    def train_batch(self,x,y,lr=.002):
        pred,c=self.forward(x); batch=len(x); dy=2*(pred-y.reshape(-1,1))/batch
        g={k:np.zeros_like(v) for k,v in self.p.items()}; g['Wy']=c[-1][5].T@dy; g['by']=dy.sum(0); dh=dy@self.p['Wy'].T
        for xi,hp,z,r,n,h in reversed(c):
            dn=dh*(1-z); dz=dh*(hp-n); dhp=dh*z
            an=dn*(1-n*n); g['Wn']+=xi.T@an; g['Un']+=(r*hp).T@an; g['bn']+=an.sum(0); rp=an@self.p['Un'].T; dr=rp*hp; dhp+=rp*r
            ar=dr*r*(1-r); g['Wr']+=xi.T@ar; g['Ur']+=hp.T@ar; g['br']+=ar.sum(0); dhp+=ar@self.p['Ur'].T
            az=dz*z*(1-z); g['Wz']+=xi.T@az; g['Uz']+=hp.T@az; g['bz']+=az.sum(0); dh=dhp+az@self.p['Uz'].T
        self.t+=1
        for k in self.p:
            g[k]=np.clip(g[k],-5,5); self.m[k]=.9*self.m[k]+.1*g[k]; self.v[k]=.999*self.v[k]+.001*g[k]*g[k]
            self.p[k]-=lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)
        return float(np.mean((pred-y.reshape(-1,1))**2))
    def predict(self,x,batch=1024): return np.concatenate([self.forward(x[i:i+batch])[0].ravel() for i in range(0,len(x),batch)])

def sequences(df,mu,sd,length=12):
    xs=[]; ys=[]; ts=[]
    for _,g in df.sort_values(['road_id','timestamp']).groupby('road_id'):
        x=((g[INPUTS].to_numpy(dtype='float32')-mu)/sd).astype('float32'); y=g.target_volume_next.to_numpy(dtype='float32'); time=g.timestamp.to_numpy()
        for i in range(length-1,len(g)): xs.append(x[i-length+1:i+1]); ys.append(y[i]); ts.append(time[i])
    return np.asarray(xs,dtype='float32'),np.asarray(ys,dtype='float32'),np.asarray(ts)
def run():
    d=pd.read_csv(DATA,parse_dates=['timestamp']).sort_values(['road_id','timestamp']); timestamps=np.sort(d.timestamp.unique()); train_end=timestamps[int(.70*len(timestamps))-1]; val_end=timestamps[int(.85*len(timestamps))-1]
    train_rows=d[d.timestamp<=train_end]; mu=train_rows[INPUTS].mean().to_numpy(); sd=train_rows[INPUTS].std().replace(0,1).to_numpy()
    x,y,t=sequences(d,mu,sd); train=t<=np.datetime64(train_end); val=(t>np.datetime64(train_end))&(t<=np.datetime64(val_end))
    # An evenly spaced 50,000-sequence training subset keeps this pure NumPy implementation reproducible on CPU.
    idx=np.where(train)[0]; idx=idx[np.linspace(0,len(idx)-1,min(50000,len(idx)),dtype=int)]; xv,yv=x[val],y[val]
    ym,ys=y[idx].mean(),y[idx].std(); model=GRURegressor(len(INPUTS)); rng=np.random.default_rng(42); best=np.inf; best_p=None; patience=0; history=[]
    for epoch in range(1,31):
        order=rng.permutation(idx); loss=[]
        for start in range(0,len(order),256):
            bi=order[start:start+256]; loss.append(model.train_batch(x[bi],(y[bi]-ym)/ys))
        pred=model.predict(xv)*ys+ym; rmse=mean_squared_error(yv,pred)**.5; history.append({'epoch':epoch,'train_mse_scaled':float(np.mean(loss)),'validation_rmse':float(rmse)})
        if rmse<best-0.05: best=rmse; best_p={k:v.copy() for k,v in model.p.items()}; patience=0
        else: patience+=1
        if patience>=5: break
    model.p=best_p; pred=model.predict(xv)*ys+ym; mape=mean_absolute_percentage_error(yv,pred)*100; rmse=mean_squared_error(yv,pred)**.5
    np.savez(MODELS/'gru_numpy_volume.npz',**model.p,input_mean=mu,input_std=sd,target_mean=ym,target_std=ys,input_features=np.array(INPUTS))
    pd.DataFrame(history).to_csv(REPORTS/'gru_training_history.csv',index=False)
    result={'model':'NumPy GRU','sequence_length':12,'input_features':INPUTS,'hidden_units':20,'epochs_completed':len(history),'training_sequences':len(idx),'validation_sequences':len(yv),'validation_mape':float(mape),'validation_rmse':float(rmse),'random_forest_validation_rmse':60.9376,'beats_random_forest':bool(rmse<60.9376),'train_end':str(train_end),'validation_end':str(val_end)}
    (MODELS/'gru_model_card.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':run()
