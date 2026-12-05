import numpy as np,time,csv
from pathlib import Path
from scipy.stats import t
from collections import defaultdict
start=time.perf_counter(); rows=[]; n=12; B=96; methods=['scratch','memory','gated','mixed']; pairs=np.array([(i,j) for i in range(n) for j in range(i+1,n)])
for seed in range(32):
 rng=np.random.default_rng(49000+seed); g=rng.permutation(n).reshape(4,3); tasks=[]
 for ep in range(12):
  if ep in (6,10):g=rng.permutation(n).reshape(4,3)
  tasks.append((g.copy(),rng.integers(2,size=n),rng.integers(2,size=n)))
 for method in methods:
  r=np.random.default_rng(80000+seed); mem=np.zeros(len(pairs));
  for ep,(g,target,x0) in enumerate(tasks):
   ts=time.perf_counter(); calls=0; best=-1.; x=x0.copy(); trace={}; edges=[]
   def ev(y):
    global calls,best,x
    k=(y==target)[g].sum(1); v=np.mean(.8*(k%2==1)+.2*k/3); calls+=1
    if v>best+1e-10:best=v;x=y.copy()
    if calls in (32,64,96):trace[calls]=best
    return v
   base=ev(x0)
   if method!='mixed':
    singles=[]
    for i in range(n):
     y=x0.copy();y[i]^=1;singles.append(ev(y))
    order=r.permutation(len(pairs)); ranked=order[np.argsort(-mem[order],kind='stable')]; chosen=list(ranked[:12]) if method in ('memory','gated') else []
    chosen+= [j for j in order if j not in chosen][:24-len(chosen)]
    hits=[]
    for j in chosen:
     a,b=pairs[j];y=x0.copy();y[[a,b]]^=1;hit=abs(ev(y)-singles[a]-singles[b]+base)>1e-9;hits.append(hit)
     if hit:edges.append(j)
    if method=='memory':edges=list(set(edges)|set(np.flatnonzero(mem>0)))
    if method=='gated':
     for j,h in zip(chosen,hits):mem[j]=float(h)
     # use only verified edges; memory prioritizes future probes
    elif method=='memory':
     for j,h in zip(chosen,hits):mem[j]=max(mem[j],float(h))
   while calls<B:
    y=x.copy()
    if edges and r.random()<.65:idx=pairs[r.choice(edges)]
    else:idx=r.choice(n,r.integers(1,4),replace=False)
    y[idx]^=1;ev(y)
   truth={tuple(sorted((a,b))) for group in g for a in group for b in group if a<b}; pred={tuple(pairs[j]) for j in edges}; recall=len(pred&truth)/len(truth); precision=len(pred&truth)/max(1,len(pred))
   for b,q in trace.items():rows.append((seed,ep,method,b,q,q>=1-1e-9,recall,precision,time.perf_counter()-ts if b==B else 0))
p=Path(__file__).with_name('genesis_049_raw.csv');
with p.open('w') as f:
 w=csv.writer(f);w.writerow(['seed','episode','method','budget','quality','solved','recall','precision','seconds']);w.writerows(rows)
import pandas as pd
D=pd.read_csv(p); F=D[D.budget==B]; print(F.groupby('method')[['quality','solved','recall','precision','seconds']].mean());print(F.groupby(['episode','method']).quality.mean().unstack());print(D.groupby(['method','budget']).quality.mean().unstack());
for label,eps in [('stable',[2,3,4,5,8,9,11]),('shift',[6,10]),('all',list(range(12)))]:
 P=F[F.episode.isin(eps)].groupby(['seed','method']).quality.mean().unstack();d=P.gated-P.scratch;print(label,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,31)*d.std(ddof=1)/np.sqrt(32))
print('calls',32*12*4*B,'runtime',time.perf_counter()-start)
