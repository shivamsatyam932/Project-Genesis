import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); rows=[]; costs=[]; rates=np.array([.01,.05,.2,.8,3.2]); B=64
# Two datasets; binary pretrained models, task shifts in standardized feature space.
for seed in range(24):
 for domain,loader in [('digits',load_digits),('cancer',load_breast_cancer)]:
  r=np.random.default_rng(4400+seed); X,y=loader(return_X_y=True)
  if domain=='digits':y=y%2
  a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=seed)
  sc=StandardScaler().fit(X[a]); X=np.clip(sc.transform(X),-4,4); X=np.c_[X,np.ones(len(X))]; model=LogisticRegression(max_iter=300).fit(X[a,:-1],y[a]); w0=np.r_[model.coef_[0],model.intercept_]
  def bank(pool,n,shift):
   F=[]; L=[]; A=[]; K=[]
   for j in range(n):
    k=[4,16][j%2]; ix=np.concatenate([r.choice(pool[y[pool]==c],k//2+16,False) for c in [0,1]]); z=X[ix].copy(); v=y[ix]; mask=np.tile(np.r_[np.ones(k//2,bool),np.zeros(16,bool)],2)
    if shift==0:z[:,:-1]+=r.normal(0,.4,z[:,:-1].shape)
    elif shift==1:z[:,:-1]*=r.choice([-1,1],X.shape[1]-1,p=[.3,.7])
    else:z[:,:-1]=z[:,:-1]*r.uniform(.3,1.7,X.shape[1]-1)+r.normal(0,.7,X.shape[1]-1)
    h,q=z[mask],z[~mask]; l,u=v[mask],v[~mask]; s=h@w0; F.append([np.log1p(np.mean(np.logaddexp(0,s)-l*s)),np.log1p(np.mean(h*h)),np.log(k)]); K.append(k); ls=[]; ac=[]
    for lr in rates:
     w=w0.copy()
     for _ in range(8):w-=lr*(h.T@(expit(h@w)-l)/k+.01*w)
     s=q@w;ls.append(np.mean(np.logaddexp(0,s)-u*s));ac.append(np.mean((s>0)==u))
    L.append(ls);A.append(ac)
   return np.array(F),np.array(L),np.array(A),np.array(K)
  # Rule: two thresholds on independently selectable features, four leaf rates.
  def randomg(r):return np.r_[r.integers(3,size=2),r.uniform(0,3,2),r.integers(5,size=4)]
  def mutate(g,r):
   g=g.copy(); i=r.integers(8)
   if i<2:g[i]=r.integers(3)
   elif i<4:g[i]=np.clip(g[i]+r.normal(0,.4),0,3)
   else:g[i]=r.integers(5)
   return g
  def arm(g,d):
   f=d[0];return g[4:].astype(int)[2*(f[:,int(g[0])]>g[2]).astype(int)+(f[:,int(g[1])]>g[3])]
  def score(g,d):return d[1][np.arange(len(d[0])),arm(g,d)].mean()
  for shift in [0,1,2]:
   d=bank(m,80,shift); audit=bank(e,100,shift)
   initial=np.array([0,1,.5,.5,2,2,2,2],float)
   for method in ['greedy','random','scheduled','stagnation','chain']:
    ts=time.perf_counter(); rng=np.random.default_rng(9000+seed); best=initial.copy(); val=score(best,d); i=1; stale=0; long=0
    while i<B:
     h=4 if method=='chain' or (method=='scheduled' and i>=32) or (method=='stagnation' and stale>=8) else 1
     h=min(h,B-i); g=best.copy(); old=val
     for j in range(h):
      g=randomg(rng) if method=='random' else mutate(g,rng); v=score(g,d);i+=1;long+=int(h>1)
      if v<val:best=g.copy();val=v
     stale=0 if val<old else stale+h
    costs.append((domain,shift,seed,method,time.perf_counter()-ts,long))
    ar=arm(best,audit)
    for k in [4,16]:
     ix=np.where(audit[3]==k)[0];rows.append((domain,shift,seed,method,k,audit[1][ix,ar[ix]].mean(),audit[2][ix,ar[ix]].mean()))
   for j,lr in enumerate(rates):
    for k in [4,16]:
     ix=audit[3]==k;rows.append((domain,shift,seed,'fixed'+str(lr),k,audit[1][ix,j].mean(),audit[2][ix,j].mean()))
D=pd.DataFrame(rows,columns=['domain','shift','seed','method','k','loss','acc']);C=pd.DataFrame(costs,columns=['domain','shift','seed','method','seconds','long']);D.to_csv(Path(__file__).with_name('genesis_044_raw.csv'),index=False);C.to_csv(Path(__file__).with_name('genesis_044_cost.csv'),index=False)
print(D.groupby(['domain','method'])[['loss','acc']].mean().round(5));print('shift 2',D[D['shift']==2].groupby(['domain','method'])[['loss','acc']].mean().round(5));print('sample',D.groupby(['method','k']).acc.mean().unstack().round(5));print('cost',C.groupby('method')[['seconds','long']].sum());P=D.groupby(['seed','method']).loss.mean().unstack();
for m in ['greedy','random','scheduled','chain']:
 x=P.stagnation-P[m];print(m,x.mean(),x.mean()+np.array([-1,1])*t.ppf(.975,23)*x.std(ddof=1)/np.sqrt(24))
print('runtime',time.perf_counter()-start,'rows',len(D))
