import numpy as np,time,pandas as pd
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); rows=[]; n=24; B=384
# Hidden disjoint groups, varying sizes; overlapping challenge adds extra triples.
for seed in range(20):
 for family in ['pair','parity','overlap']:
  for task in range(4):
   rng=np.random.default_rng(48000+seed*100+task+10000*['pair','parity','overlap'].index(family)); p=rng.permutation(n); groups=[p[i:i+size] for i,size in zip([0,2,5,9,12,16,20],[2,3,4,3,4,4,4])]; target=rng.integers(2,size=n); x0=rng.integers(2,size=n)
   if family=='overlap': groups+= [rng.choice(n,3,replace=False) for _ in range(4)]
   masks=np.zeros((len(groups),n),int)
   for i,g in enumerate(groups):masks[i,g]=1
   sizes=masks.sum(1)
   def score(x):
    k=masks@(x==target); z=k/sizes
    return np.mean(.8*(k==sizes)+.2*z if family=='pair' else .8*(k%2==sizes%2)+.2*z)
   for method in ['mixed','full','sparse','adaptive','random_probe']:
    r=np.random.default_rng(90000+seed*100+task); x=x0.copy(); v=score(x); base=v; calls=1; trace={}; ts=time.perf_counter(); edges=np.zeros((n,n)); singles=[]; pairs=[(i,j) for i in range(n) for j in range(i+1,n)]; r.shuffle(pairs)
    def ev(y):
     global calls,x,v
     w=score(y); calls+=1
     if w>v+1e-10:x=y.copy();v=w
     if calls in [64,128,256,384]:trace[calls]=v
     return w
    if method!='mixed':
     for i in range(n):
      y=x0.copy();y[i]^=1;singles.append(ev(y))
     pending=pairs.copy(); limit=276 if method=='full' else 72
     for step in range(limit):
      if method=='adaptive' and step>=24 and step%3!=0:
       # prioritize closing triangles or extending known components
       a,b=max(pending,key=lambda ij: (edges[ij[0]]@edges[ij[1]], min(edges[ij[0]].sum(),edges[ij[1]].sum())))
       pending.remove((a,b))
      else:a,b=pending.pop(0)
      y=x0.copy();y[[a,b]]^=1; w=ev(y); edges[a,b]=edges[b,a]=abs(w-singles[a]-singles[b]+base)>1e-9
     if method=="random_probe":edges=np.zeros_like(edges)
     if method=='random_probe':
      for a,b in pairs[:72]:edges[a,b]=edges[b,a]=1
    # use local neighborhoods, no known group sizes
    while calls<B:
     y=x.copy(); a=r.integers(n); neighbors=np.flatnonzero(edges[a]);
     if len(neighbors) and r.random()<.65:
      pool=np.r_[a,neighbors]; idx=r.choice(pool,r.integers(1,min(4,len(pool))+1),replace=False)
     else:idx=r.choice(n,r.integers(1,5),replace=False)
     y[idx]^=1;ev(y)
    for b,q in trace.items():rows.append((seed,family,task,method,b,q,q>=1-1e-9,time.perf_counter()-ts if b==B else 0))
R=pd.DataFrame(rows,columns=['seed','family','task','method','budget','quality','solved','seconds']);R.to_csv(Path(__file__).with_name('genesis_048_raw.csv'),index=False)
print(R[R.budget==B].groupby(['family','method'])[['quality','solved','seconds']].mean().round(4));print(R.groupby(['family','method','budget']).quality.mean().unstack().round(4))
for f in R.family.unique():
 p=R[(R.family==f)&(R.budget==B)].groupby(['seed','method']).quality.mean().unstack()
 for m in ['sparse','mixed','full']:
  d=p.adaptive-p[m]; print(f,m, d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,19)*d.std(ddof=1)/np.sqrt(20))
print('calls',20*3*4*5*B,'runtime',time.perf_counter()-start)
