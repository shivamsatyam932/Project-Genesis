import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.tree import DecisionTreeRegressor
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); D=12; H=8; B=64
# Vectorized counterfactual rollouts: same starting state, three strategies.
def task(r,f):
 target=r.integers(2,size=D); weights=r.uniform(.5,1.5,4); mask=np.array([f==1 or (f==2 and i%2) or (f==3 and i!=0) for i in range(4)])
 def score(x):
  k=(x==target).reshape(-1,4,3).sum(2); return np.where(mask,np.where(k==3,1,(2-k)/3),k/3)@weights/weights.sum()
 return score
def step(x,v,a,r,score):
 y=x.copy()
 if a==2:y=r.integers(2,size=D)
 else:y[r.choice(D,[1,3][a],replace=False)]^=1
 w=score(y)[0];return (y,w) if w>v else (x,v)
def rollout(x,v,a,r,score,h):
 vals=[]
 for _ in range(h):
  x,v=step(x,v,a if a<3 else r.integers(3),r,score);vals.append(v)
 return x,v,vals
def feat(v,stale,i):return [v,stale/64,i/64]
rows=[]; traincost=0; fitsecs=0
for seed in range(24):
 r=np.random.default_rng(46000+seed); X=[]; Y=[]; Z=[]
 for f in [0,1]:
  for j in range(12):
   s=task(r,f);x=r.integers(2,size=D);v=s(x)[0];stale=0;traincost+=1
   for i in range(0,56,8):
    outcomes=[]
    for a in range(4):
     xx,vv,vs=rollout(x,v,a,r,s,H);traincost+=H;X.append(feat(v,stale,i)+[a]);Y.append(vs[0]-v);Z.append(vv-v);outcomes.append((xx,vv))
    xx,vv=outcomes[r.integers(4)];stale=0 if vv>v else stale+8;x,v=xx,vv
 ts=time.perf_counter(); models=[DecisionTreeRegressor(max_depth=5,min_samples_leaf=20,random_state=seed).fit(X,y) for y in [Y,Z]];fitsecs+=time.perf_counter()-ts
 for f in range(4):
  for j in range(4):
   for p in ['immediate','horizon','uniform','single','triple','mixed','restart']:
    rr=np.random.default_rng(800000+seed*1000+f*100+j);s=task(rr,f);x=rr.integers(2,size=D);v=s(x)[0];stale=0;trace={};ts=time.perf_counter()
    # initial evaluation plus 63 proposals; block decisions at 1,9,...
    for i in range(1,B):
     if (i-1)%H==0:
      if p in ['immediate','horizon']:a=int(np.argmax(models[p=='horizon'].predict([feat(v,stale,i)+[k] for k in range(4)])))
      elif p=='uniform':a=rr.integers(4)
      else:a={'single':0,'triple':1,'restart':2,'mixed':3}[p]
     old=v;x,v=step(x,v,a if a<3 else rr.integers(3),rr,s);stale=0 if v>old else stale+1
     if i+1 in [8,16,32,64]:trace[i+1]=v
    elapsed=time.perf_counter()-ts
    for b,q in trace.items():rows.append((seed,f,j,p,b,q,int(q>=1-1e-10),elapsed if b==64 else 0))
R=pd.DataFrame(rows,columns=['seed','family','task','policy','budget','quality','solved','seconds']);R.to_csv(Path(__file__).with_name('genesis_046_raw.csv'),index=False)
print(R[R.budget==64].groupby(['family','policy'])[['quality','solved','seconds']].mean().round(5));print('transfer curves',R[R.family>=2].groupby(['policy','budget']).quality.mean().unstack().round(5));P=R[(R.family>=2)&(R.budget==64)].groupby(['seed','policy']).quality.mean().unstack()
for p in P.columns:
 if p!='horizon':
  d=P.horizon-P[p];print(p,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,23)*d.std(ddof=1)/np.sqrt(24))
print('train objective calls',traincost,'test calls',24*4*4*7*64,'fit seconds',fitsecs,'runtime',time.perf_counter()-start)
