import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeRegressor
from scipy.special import expit
X,y=load_digits(return_X_y=True); X=X/16
rates=np.array([0,.01,.1,.3,1.]); rows=[]; start=time.perf_counter()
for seed in range(8):
 r=np.random.default_rng(2100+seed); a,b=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=2100+seed); m,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=2100+seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=seed,early_stopping=True).fit(X[a],y[a])
 def task(pool,shift,k):
  c=r.choice(10,2,replace=False); ix=np.concatenate([r.choice(pool[y[pool]==j],24,replace=False) for j in c]); z=X[ix].copy()
  if shift=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
  if shift=='mask': z[:,r.choice(64,24,replace=False)]=0
  if shift=='invert': z=1-z
  h=np.c_[np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]),np.ones(48)]; lab=np.repeat([0,1],24); sup=np.r_[0:k,24:24+k]; q=np.r_[8:24,32:48]; w=np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]]; return h[sup],lab[sup],h[q],lab[q],w
 def feat(d):
  h,l,q,v,w=d; z=h@w; p=expit(z); g=h.T@(p-l)/len(l); return [np.mean(np.logaddexp(0,z)-l*z),np.mean((z>0)!=l),np.linalg.norm(g),np.mean(abs(z))]
 def run(d,lr):
  h,l,q,v,w=d; w=w.copy()
  for i in range(12 if lr else 0): w-=lr*(h.T@(expit(h@w)-l)/len(l)+.01*w)
  z=q@w; return np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z)
 meta=[task(m,['clean','noise'][i%2],4) for i in range(120)]; models={}; fixed={}
 for n in (30,120):
  tick=time.perf_counter(); f=np.array([feat(d) for d in meta[:n]]); scores=np.array([[run(d,k)[1] for k in rates] for d in meta[:n]]); models[n]=DecisionTreeRegressor(max_depth=2,min_samples_leaf=8,random_state=seed).fit(f,scores); fixed[n]=rates[scores.mean(0).argmin()]; print('train',seed,n,round(time.perf_counter()-tick,4),fixed[n])
 for shift in ('clean','noise','mask','invert'):
  for k in (2,4,8):
   for j in range(20):
    d=task(t,shift,k)
    for name in r.permutation(['zero','fixed','heuristic','global30','global120','tree30','tree120']):
     tick=time.perf_counter()
     if name=='zero': lr=0
     elif name=='fixed': lr=.3
     elif name=='heuristic': lr=.3 if feat(d)[0]>.3 else .01
     elif name.startswith('global'): lr=fixed[int(name[6:])]
     else: lr=rates[models[int(name[4:])].predict([feat(d)])[0].argmin()]
     acc,loss=run(d,lr); rows.append((seed,shift,k,name,acc,loss,time.perf_counter()-tick,12 if lr else 0))
import pandas as pd
D=pd.DataFrame(rows,columns=['seed','shift','k','method','acc','loss','seconds','updates']); D.to_csv('/mnt/data/genesis_021_raw.csv',index=False)
print(D.groupby('method')[['acc','loss','seconds','updates']].mean().to_string());print(D.groupby(['shift','method']).acc.mean().unstack().to_string());print(D.groupby(['k','method']).acc.mean().unstack().to_string()); p=D.groupby(['seed','method']).acc.mean().unstack();
for b in ['global120','fixed','heuristic','zero']:
 d=p.tree120-p[b];print('paired',b,d.mean(),d.std(ddof=1)/np.sqrt(8))
print('runtime',time.perf_counter()-start)
