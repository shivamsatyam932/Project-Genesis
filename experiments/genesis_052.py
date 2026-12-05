import numpy as np, pandas as pd, time
from pathlib import Path
from scipy.stats import t
N=60; E=12; B=24; S=32
# Independent Markov bits; downstream decision: select 15 active items.
def run(seed,drift,noise,method,weight=1,assumed=None):
 r=np.random.default_rng(seed); q=np.random.default_rng(seed+100000); z=r.random(N)<.25; p=np.full(N,.25); rows=[]
 for ep in range(E):
  if ep:
   reset=r.random(N)<drift; z[reset]=r.random(N)[reset]<.25
   p=(1-(drift if assumed is None else assumed))*p+(drift if assumed is None else assumed)*.25
  flips=r.random((B,N))<noise; hits=0
  for j in range(B):
   # For equal symmetric noise, mutual information ranks by posterior entropy.
   u=4*p*(1-p); rank={'random':np.zeros(N),'positive':p,'uncertainty':u,'hybrid':weight*u+(1-weight)*p}[method]
   i=np.argmax(rank+q.random(N)*1e-9); y=z[i]^flips[j,i]; hits+=z[i]
   a=1-noise if y else noise; b=noise if y else 1-noise
   p[i]=p[i]*a/(p[i]*a+(1-p[i])*b)
   if j+1 in (8,16,24):
    pred=np.argsort(-p)[:15]; rows.append((seed,drift,noise,method,ep,j+1,hits/(j+1),np.mean((p-z)**2),z[pred].mean(),np.mean((p>=.5)==z)))
 return rows
cols=['seed','drift','noise','method','episode','budget','hit','brier','utility','accuracy']
start=time.perf_counter(); dev=[]
for w in [0,.25,.5,.75,1]:
 a=pd.DataFrame([x for s in range(12) for d,n in [(.1,.1),(.35,.2)] for x in run(s,d,n,'hybrid',w)],columns=cols); dev.append((w,a[a.budget==24].utility.mean()))
w=max(dev,key=lambda x:x[1])[0]; print('development',dev,'selected',w)
rows=[]; times={}
for m in ['random','positive','uncertainty','hybrid']:
 ts=time.perf_counter()
 for s in range(1000,1032):
  for d,n in [(.1,.1),(.35,.2),(.7,.3),(1,.3)]:rows+=run(s,d,n,m,w)
 times[m]=time.perf_counter()-ts
D=pd.DataFrame(rows,columns=cols); D.to_csv(Path(__file__).with_name('genesis_052_raw.csv'),index=False); F=D[D.budget==24];print(F.groupby(['drift','method'])[['hit','brier','utility','accuracy']].mean().round(4));print(D.groupby(['method','budget'])[['brier','utility']].mean().round(4))
for d in F.drift.unique():
 p=F[F.drift==d].groupby(['seed','method']).utility.mean().unstack();v=p.uncertainty-p.random; print('uncertainty-random',d,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,31)*v.std(ddof=1)/np.sqrt(32))
# challenge: wrong drift assumption on high drift
C=pd.DataFrame([x for s in range(2000,2032) for m in ['random','positive','uncertainty','hybrid'] for x in run(s,.7,.3,m,w,assumed=.1)],columns=cols);print('misspecified',C[C.budget==24].groupby('method')[['brier','utility']].mean().round(4)); print('seconds',times,'total',time.perf_counter()-start)
