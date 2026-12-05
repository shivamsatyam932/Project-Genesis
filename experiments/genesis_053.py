import numpy as np, pandas as pd, time
from scipy.stats import t
from pathlib import Path
N=60; K=15; B=24; E=12
methods=['random','uncertainty','positive_unique','voi','voi_unique']
def run(seed,d,n,m,wrong=False):
 r=np.random.default_rng(seed); q=np.random.default_rng(seed+100000); z=r.random(N)<.25; p=np.full(N,.25); rows=[]
 for ep in range(E):
  if ep:
   reset=r.random(N)<d; z[reset]=r.random(N)[reset]<.25; a=.1 if wrong else d; p=(1-a)*p+a*.25
  flips=r.random((B,N))<n; seen=np.zeros(N,bool)
  for j in range(B):
   h=n+(1-2*n)*p; plus=p*(1-n)/h; minus=p*n/(1-h)
   if m.startswith('voi'):
    order=np.argsort(-p); cutoff=np.full(N,p[order[K-1]]); cutoff[order[:K]]=p[order[K]]
    score=h*np.maximum(plus,cutoff)+(1-h)*np.maximum(minus,cutoff)-np.maximum(p,cutoff)
   elif m=='uncertainty': score=p*(1-p)
   elif m=='positive_unique': score=p.copy()
   else: score=np.zeros(N)
   if m.endswith('unique'): score[seen]=-np.inf
   i=np.argmax(score+q.random(N)*1e-10); seen[i]=True; p[i]=plus[i] if z[i]^flips[j,i] else minus[i]
   if j+1 in (8,16,24):
    pred=np.argsort(-p)[:K]; rows.append((seed,d,n,wrong,m,ep,j+1,z[pred].mean(),np.mean((p-z)**2),np.mean((p>=.5)==z),seen.sum()))
 return rows
if __name__=='__main__':
 start=time.perf_counter(); rows=[]; times={}
 for m in methods:
  ts=time.perf_counter()
  for s in range(3000,3032):
   for d,n in [(.1,.1),(.35,.2),(.7,.3),(1,.3)]: rows+=run(s,d,n,m)
  for s in range(4000,4032): rows+=run(s,.7,.3,m,True)
  times[m]=time.perf_counter()-ts
 D=pd.DataFrame(rows,columns=['seed','drift','noise','wrong','method','episode','budget','utility','brier','accuracy','coverage']); D.to_csv(Path(__file__).with_name('genesis_053_raw.csv'),index=False)
 F=D[D.budget==24]; print(F.groupby(['wrong','drift','method'])[['utility','brier','accuracy','coverage']].mean().round(4).to_string()); print(D[~D.wrong].groupby(['method','budget'])[['utility','brier']].mean().round(4));
 for (w,d),g in F.groupby(['wrong','drift']):
  p=g.groupby(['seed','method']).utility.mean().unstack()
  for b in ['random','uncertainty','positive_unique','voi_unique']:
   v=p.voi-p[b]; h=t.ppf(.975,31)*v.std(ddof=1)/np.sqrt(32); print(w,d,b, np.round([v.mean(),v.mean()-h,v.mean()+h],4))
 print('seconds',times,'total',time.perf_counter()-start)
