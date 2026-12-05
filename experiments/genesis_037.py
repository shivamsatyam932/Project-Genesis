import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16
rates=np.array([.03,.15,.6,2.4]); policies=['stationary','discounted','window','reset','random','fixed_0','fixed_1','fixed_2','fixed_3']; rows=[]; costs={p:0. for p in policies}
for seed in range(12):
 r=np.random.default_rng(3700+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=seed)
 net=LogisticRegression(max_iter=300).fit(X[a],y[a]); W=np.c_[net.coef_,net.intercept_]
 def task(pool,k,regime,challenge=False):
  c=r.choice(10,2,False); ix=np.stack([r.choice(pool[y[pool]==j],k+16,False) for j in c]); z=X[ix].copy();
  if regime==1: z=1-z
  if regime==2: z=np.roll(z.reshape(2,k+16,8,8),2,axis=-1).reshape(z.shape)
  if challenge: z=np.clip(z+r.normal(0,.2,z.shape),0,1)
  z=np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1); return z[:,:k].reshape(-1,65),np.repeat([0,1],k),z[:,k:].reshape(-1,65),np.repeat([0,1],16),W[c[1]]-W[c[0]]
 def run(task,arm):
  h,l,q,v,w=task; w=w.copy()
  for _ in range(12): w-=rates[arm]*(h.T@(expit(h@w)-l)/len(l)+.01*w)
  z=q@w; return np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z)
 for k in [2,8]:
  hist={p:[] for p in policies}; rng={p:np.random.default_rng(9000+seed*10+k) for p in policies}
  for j in range(180):
   regime=[0,1,2,0,2,1][j//30]; f=task(m,k,regime); audit=task(e,k,regime); transfer=task(e,k,regime,True)
   for p in policies:
    ts=time.perf_counter(); H=hist[p]; recent=H[-24:] if p=='window' else H
    if p=='reset' and len(H)>=12 and j%6==0:
     # compare recent loss to preceding observations; reset only from feedback
     if np.mean([x[1] for x in H[-6:]])>np.mean([x[1] for x in H[-12:-6]])+.15: H.clear();recent=H
    n=np.zeros(4); s=np.zeros(4)
    for age,(arm,loss) in enumerate(reversed(recent)):
     weight=.92**age if p=='discounted' else 1.; n[arm]+=weight;s[arm]-=weight*loss
    coin=rng[p].random(); randomarm=rng[p].integers(4)
    if p.startswith('fixed'): arm=int(p[-1])
    elif p=='random' or coin<.15: arm=randomarm
    else: arm=int(np.argmax(np.where(n>0,s/np.maximum(n,1e-12)+.12*np.sqrt(np.log(n.sum()+2)/np.maximum(n,1e-12)),np.inf)))
    _,loss=run(f,arm); H.append((arm,loss)); acc,al=run(audit,arm); ta,tl=run(transfer,arm); costs[p]+=time.perf_counter()-ts
    rows.append((seed,k*2,j,regime,p,arm,acc,al,ta,tl))
D=pd.DataFrame(rows,columns=['seed','examples','round','regime','policy','arm','acc','loss','transfer_acc','transfer_loss']); D.to_csv(Path(__file__).with_name('genesis_037_raw.csv'),index=False)
print(D.groupby('policy')[['acc','loss','transfer_acc','transfer_loss']].mean().to_string());print('sample accuracy',D.groupby(['policy','examples']).acc.mean().unstack().to_string());print('regime loss',D.groupby(['policy','regime']).loss.mean().unstack().to_string());print('early after switch',D[D['round']%30<10].groupby('policy').loss.mean().to_string());print('late',D[D['round']%30>=20].groupby('policy').loss.mean().to_string());P=D.groupby(['seed','policy']).loss.mean().unstack();
for p in ['discounted','window','reset']:
 d=P[p]-P.stationary; print(p,'vs stationary',d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12))
print('policy seconds',costs);print('rows',len(D),'updates per policy',len(D)//len(policies)*36,'runtime',time.perf_counter()-start)
