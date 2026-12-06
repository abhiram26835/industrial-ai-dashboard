import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); h=max(8,min(64,d*2)); self.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,max(2,h//4)),nn.ReLU(),nn.Linear(max(2,h//4),h),nn.ReLU(),nn.Linear(h,d))
    def forward(self,x): return self.net(x)
class CNNLSTM(nn.Module):
    def __init__(self,d):
        super().__init__(); self.conv=nn.Conv1d(d,32,3,padding=1); self.lstm=nn.LSTM(32,24,batch_first=True); self.out=nn.Linear(24,1)
    def forward(self,x):
        x=torch.relu(self.conv(x.transpose(1,2))).transpose(1,2); return self.out(self.lstm(x)[0][:,-1]).squeeze(-1)
def fit_net(model,x,y,loss,epochs=12):
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)),batch_size=128,shuffle=True)
    model.train()
    for _ in range(epochs):
        for a,b in loader:
            opt.zero_grad(); l=loss(model(a),b); l.backward(); opt.step()
    model.eval(); return model
def predict(model,x):
    with torch.no_grad(): return np.concatenate([model(torch.tensor(a,dtype=torch.float32)).numpy() for a in np.array_split(x,max(1,int(np.ceil(len(x)/512))))])
def run(df,features,label,positive,window):
    torch.manual_seed(42); torch.set_num_threads(1)
    n=len(df); cut=int(n*.7)
    if n<max(80,window*3): raise ValueError('Need at least 80 rows and three sequence windows.')
    raw=df[features].replace([np.inf,-np.inf],np.nan).to_numpy(dtype=float)
    if np.isnan(raw[:cut]).all(axis=0).any(): raise ValueError('A selected parameter has no valid training values.')
    imp=SimpleImputer(strategy='median'); scaler=StandardScaler(); a=scaler.fit_transform(imp.fit_transform(raw[:cut])); b=scaler.transform(imp.transform(raw[cut:])); x=np.vstack([a,b]); y=None
    if label:
        if df[label].isna().any(): raise ValueError('Target contains missing labels.')
        y=(df[label].astype(str)==str(positive)).astype(int).to_numpy()
        if len(np.unique(y[:cut]))!=2: raise ValueError('Training period must contain both target classes.')
    normal=a if y is None else a[y[:cut]==0]
    ae=fit_net(AE(x.shape[1]),normal,normal,nn.MSELoss())
    err=((predict(ae,x)-x)**2).mean(axis=1); baseline=max(float(np.quantile(err[:cut] if y is None else err[:cut][y[:cut]==0],.95)),1e-8)
    ae_score=err[cut:]/(err[cut:]+baseline)
    scores={'Autoencoder':ae_score}; notes=[]
    if y is None:
        # Distillation of AE pseudo-labels, not independently validated failure prediction.
        target=(err[:cut]>baseline).astype(int); notes.append('Unlabelled mode: Random Forest, XGBoost and CNN-LSTM learn autoencoder-derived pseudo-labels; scores are not validated failure probabilities.')
    else: target=y[:cut]
    if len(np.unique(target))<2: raise ValueError('Training targets have only one class; choose a more varied dataset.')
    rf=RandomForestClassifier(n_estimators=100,class_weight='balanced',random_state=42,n_jobs=1).fit(a,target)
    xb=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.08,n_jobs=1,random_state=42,eval_metric='logloss').fit(a,target)
    scores['Random Forest']=rf.predict_proba(b)[:,1]; scores['XGBoost']=xb.predict_proba(b)[:,1]
    # Windows end at the prediction row, never include future observations.
    seq=np.lib.stride_tricks.sliding_window_view(x,window,axis=0).transpose(0,2,1).copy(); train_count=cut-window+1
    st=target[window-1:]; weight=max(1.,float((st==0).sum()/max(1,(st==1).sum())))
    if len(np.unique(st))<2: raise ValueError('CNN-LSTM training windows need both target classes; reduce window size.')
    net=fit_net(CNNLSTM(x.shape[1]),seq[:train_count],st,nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight)))
    logits=predict(net,seq[train_count:]); scores['CNN-LSTM']=1/(1+np.exp(-np.clip(logits,-40,40)))
    scores=pd.DataFrame(scores); scores['Ensemble']=scores.mean(axis=1)
    truth=None if y is None else y[cut:]; auc={}; curves={}
    if truth is not None and len(np.unique(truth))==2:
        for name in scores:
            auc[name]=float(roc_auc_score(truth,scores[name])); f,t,_=roc_curve(truth,scores[name]); curves[name]=(f,t)
    else: notes.append('ROC-AUC unavailable: the test period needs genuine labels with both classes.')
    train_scores={'Autoencoder':err[:cut]/(err[:cut]+baseline),'Random Forest':rf.predict_proba(a)[:,1],'XGBoost':xb.predict_proba(a)[:,1]}
    train_logits=predict(net,seq[:train_count]); train_scores['CNN-LSTM']=1/(1+np.exp(-np.clip(train_logits,-40,40)))
    accuracy={}; training_accuracy={}
    if y is not None:
        for name,values in train_scores.items():
            training_accuracy[name]=float(np.mean((values>=.5)==y[cut-len(values):cut]))
        for name in scores: accuracy[name]=float(np.mean((scores[name]>=.5)==truth))
    return dict(training_accuracy=training_accuracy,accuracy=accuracy,scores=scores,auc=auc,curves=curves,cut=cut,truth=truth,notes=notes)
