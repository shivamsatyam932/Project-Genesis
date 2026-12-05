import numpy as np, time, csv
from pathlib import Path
from scipy.stats import t
start=time.perf_counter(); rows=[]; n=12; B=96
pairs=np.array([(i,j) for i in range(n) for j in range(i+1,n)])
methods=['scratch','fixed6','fixed12','fixed18','adaptive','random_memory']
# Adaptive policy: use first six remembered probes as a diagnostic; allocate remaining probes based on hits.
for seed in range(32):
 for regime in ['stable','volatile','independent']:
  rng=np.random.default_rng(50000+seed); g=rng.permutation(n).reshape(4,3); tasks=[]
  for ep in range(12):
   if ep and (regime=='independent' or rng.random()<(.12 if regime=='stable' else .45)):g=rng.permutation(n).reshape(4,3)
   tasks.append((g.copy(),rng.integers(2,size=n),rng.integers(2,size=n)))
  for method in methods:
   r=np.random.default_rng(80000+seed); mem=np.zeros(len(pairs))
   for ep,(g,target,x0) in enumerate(tasks):
    ts=time.perf_counter(); calls=0; best=-1.; x=x0.copy(); trace={}; edges=[]
    def ev(y):
     global calls,best,x
     k=(y==target)[g].sum(1); v=np.mean(.8*(k%2==1)+.2*k/3); calls+=1
     if v>best+1e-10:best=v;x=y.copy()
     if calls in (32,64,96):trace[calls]=best
     return v
    base=ev(x0); singles=[]
    for i in range(n):
     y=x0.copy();y[i]^=1;singles.append(ev(y))
    order=r.permutation(len(pairs)); ranked=[j for j in order if mem[j]>0]; chosen=[]; hits=[]
    def probe(j):
     a,b=pairs[j];y=x0.copy();y[[a,b]]^=1;hit=abs(ev(y)-singles[a]-singles[b]+base)>1e-9;chosen.append(j);hits.append(hit)
     if hit:edges.append(j)
    quota={'scratch':0,'fixed6':6,'fixed12':12,'fixed18':18,'adaptive':6,'random_memory':12}[method]
    for j in ranked[:quota]:probe(j)
    if method=='adaptive' and chosen:
     quota=18 if np.mean(hits)>=.67 else (12 if np.mean(hits)>=.34 else 6)
     for j in ranked[len(chosen):quota]:probe(j)
    reused=len(chosen)
    for j in order:
     if len(chosen)==24:break
     if j not in chosen:probe(j)
    if method!='scratch':
     for j,h in zip(chosen,hits):mem[j]=float(h)
     if method=='random_memory':mem=r.permutation(mem)
    while calls<B:
     y=x.copy()
     if edges and r.random()<.65:idx=pairs[r.choice(edges)]
     else:idx=r.choice(n,r.integers(1,4),replace=False)
     y[idx]^=1;ev(y)
    truth={tuple(sorted((a,b))) for group in g for a in group for b in group if a<b}; pred={tuple(pairs[j]) for j in edges}
    for b,q in trace.items():rows.append((seed,regime,ep,method,b,q,q>=1-1e-9,len(pred&truth)/len(truth),reused,time.perf_counter()-ts if b==B else 0))
import pandas as pd
p=Path(__file__).with_name('genesis_050_raw.csv'); D=pd.DataFrame(rows,columns=['seed','regime','episode','method','budget','quality','solved','recall','reused','seconds']);D.to_csv(p,index=False);F=D[D.budget==B]
print(F.groupby(['regime','method'])[['quality','solved','recall','reused','seconds']].mean().round(5).to_string());print(D.groupby(['method','budget']).quality.mean().unstack().round(5));
for regime in F.regime.unique():
 P=F[F.regime==regime].groupby(['seed','method']).quality.mean().unstack()
 for m in ['scratch','fixed12','fixed18','random_memory']:
  d=P.adaptive-P[m];print(regime,m,round(d.mean(),5),np.round(d.mean()+np.array([-1,1])*t.ppf(.975,31)*d.std(ddof=1)/np.sqrt(32),5))
print('calls',len(F)*B,'runtime',time.perf_counter()-start)
