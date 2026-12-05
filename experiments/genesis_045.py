import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd,time
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); D=12; B=64
# Binary landscapes: additive, deceptive blocks, and unseen mixed blocks.
def task(r,f):
 target=r.integers(2,size=D); weights=r.uniform(.5,1.5,D//3)
 def score(x):
  k=(x==target).reshape(-1,3).sum(1); additive=k/3; trap=np.where(k==3,1,(2-k)/3)
  v=additive if f==0 else trap if f==1 else np.where(np.arange(len(k))%2,trap,additive)
  return np.dot(v,weights)/weights.sum()
 return score

def propose(x,a,r):
 if a==2:return r.integers(2,size=D)
 y=x.copy(); k=[1,3,12][a]; ix=r.choice(D,k,False); y[ix]^=1;return y

def run(f,r,policy,model=None,collect=False):
 score=task(r,f); x=r.integers(2,size=D); v=score(x); stale=0; hist=[]; rows=[]; trace=[]
 for i in range(1,B):
  feat=[v,stale/ B,i/B,np.mean(hist[-8:]) if hist else 0]
  if collect or policy=='uniform':a=r.integers(3)
  elif policy=='single':a=0
  elif policy=='triple':a=1
  elif policy=='restart':a=2
  elif policy=='heuristic':a=0 if stale<8 else 1 if stale<16 else 2
  else:a=int(np.argmax(sum(tree.predict([feat+[j] for j in range(3)]) for tree in model.estimators_)))
  y=propose(x,a,r); w=score(y); gain=max(0,w-v);rows.append((feat+[a],gain));hist.append(gain)
  if w>v:x,v=y,w;stale=0
  else:stale+=1
  if i+1 in [8,16,32,64]:trace.append((i+1,v))
 return rows,trace
rows=[]; train_n=0
for seed in range(24):
 r=np.random.default_rng(45000+seed); train=[]
 for f in [0,1]:
  for j in range(12):train.extend(run(f,r,'uniform',collect=True)[0])
 train_n+=len(train); X,y=zip(*train); model=RandomForestRegressor(n_estimators=4,max_depth=5,min_samples_leaf=12,random_state=seed,n_jobs=1).fit(X,y)
 for f in [0,1,2]:
  for j in range(4):
   for p in ['single','triple','restart','uniform','heuristic','learned']:
    ts=time.perf_counter(); _,tr=run(f,np.random.default_rng(900000+seed*1000+f*100+j),p,model); elapsed=time.perf_counter()-ts
    for b,v in tr:rows.append((seed,f,j,p,b,v,int(v>=1-1e-10),elapsed if b==64 else 0))
R=pd.DataFrame(rows,columns=['seed','family','task','policy','budget','quality','solved','seconds']);R.to_csv(Path(__file__).with_name('genesis_045_raw.csv'),index=False)
print(R[R.budget==64].groupby(['family','policy'])[['quality','solved','seconds']].mean().round(4)); print('transfer curve',R[R.family==2].groupby(['policy','budget']).quality.mean().unstack().round(4)); P=R[(R.family==2)&(R.budget==64)].groupby(['seed','policy']).quality.mean().unstack()
for p in P.columns:
 if p!='learned':
  d=P.learned-P[p];print(p,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,23)*d.std(ddof=1)/np.sqrt(24))
print('training evaluations',train_n+24*24,'test evaluations',24*3*4*6*64,'runtime',time.perf_counter()-start)
