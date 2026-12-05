import numpy as np, pandas as pd, time
from scipy.stats import t
from pathlib import Path
D=12; B=256; seeds=24; tasks=8
pairs=np.array([(i,j) for i in range(D) for j in range(i+1,D)])
methods=['linkage','random_groups','mixed','single','oracle']
start=time.perf_counter(); rows=[]
for seed in range(seeds):
 for family in ['trap','mixed','parity']:
  for task in range(tasks):
   r=np.random.default_rng(47000+seed*1000+task+100*['trap','mixed','parity'].index(family)); groups=r.permutation(D).reshape(4,3); target=r.integers(2,size=D); x0=r.integers(2,size=D)
   def score(x):
    k=(x[groups]==target[groups]).sum(axis=1)
    if family=='parity': return np.mean((k%2==1)*.8+k/3*.2)
    trap=np.where(k==3,1,(2-k)/3)
    return np.mean(trap if family=='trap' else np.where(np.arange(4)%2,trap,k/3))
   for method in methods:
    rr=np.random.default_rng(90000+seed*1000+task); x=x0.copy(); v=score(x); calls=1; trace={}; ts=time.perf_counter(); probe=x.copy(); base=v; singles=[]; edges=[]; learned=None
    def record():
     if calls in (32,64,128,256): trace[calls]=v
    def evaluate(y):
     global calls,x,v
     w=score(y); calls+=1
     if w>v+1e-12:x=y.copy();v=w
     record();return w
    if method in ('linkage','random_groups'):
     for i in range(D):
      y=probe.copy();y[i]^=1;singles.append(evaluate(y))
     for i,j in pairs:
      y=probe.copy();y[[i,j]]^=1; w=evaluate(y);edges.append(abs(w-singles[i]-singles[j]+base))
     # Both methods pay identical probe costs and retain improvements; only grouping differs.
     if method=='linkage':
      W=np.zeros((D,D));W[pairs[:,0],pairs[:,1]]=edges;W+=W.T; remaining=list(range(D)); gs=[]
      while remaining:
       a,b=max(((a,b) for a in remaining for b in remaining if a<b),key=lambda p:W[p]);c=max((c for c in remaining if c not in (a,b)),key=lambda c:W[a,c]+W[b,c]);gs.append([a,b,c]);remaining=[i for i in remaining if i not in (a,b,c)]
      learned=np.array(gs)
     else: learned=rr.permutation(D).reshape(4,3)
    elif method=='oracle':learned=groups
    while calls<B:
     y=x.copy()
     if learned is not None and rr.random()<.5: idx=learned[rr.integers(4)]; idx=rr.choice(idx,rr.integers(1,4),replace=False)
     else: idx=rr.choice(D,1 if method=='single' or rr.random()<.5 else 3,replace=False)
     y[idx]^=1;evaluate(y)
    elapsed=time.perf_counter()-ts
    recovery=np.nan if learned is None else np.mean([any(set(g)==set(h) for h in groups) for g in learned])
    for b,q in trace.items():rows.append((seed,family,task,method,b,q,int(q>=1-1e-10),elapsed if b==B else 0,recovery))
R=pd.DataFrame(rows,columns=['seed','family','task','method','budget','quality','solved','seconds','recovery']);R.to_csv(Path(__file__).with_name('genesis_047_raw.csv'),index=False)
print(R[R.budget==B].groupby(['family','method'])[['quality','solved','seconds','recovery']].mean().round(4).to_string());print(R.groupby(['family','method','budget']).quality.mean().unstack().round(4).to_string())
for f in R.family.unique():
 P=R[(R.family==f)&(R.budget==B)].groupby(['seed','method']).quality.mean().unstack()
 for m in ['mixed','random_groups']:
  d=P.linkage-P[m];print(f,m,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,23)*d.std(ddof=1)/np.sqrt(24))
print('calls',seeds*tasks*3*len(methods)*B,'runtime',time.perf_counter()-start)
