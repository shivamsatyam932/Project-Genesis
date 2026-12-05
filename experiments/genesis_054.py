import numpy as np, pandas as pd, time
from pathlib import Path
from scipy.stats import t
N=60; B=24; E=12
# All policies use the same candidate scoring computation and no repeated probes.
weights=[0,.25,.5,.75,1.]
def run(seed,d,n,k,w,wrong=False):
 r=np.random.default_rng(seed); q=np.random.default_rng(seed+100000); z=r.random(N)<.25; p=np.full(N,.25); rows=[]
 for ep in range(E):
  if ep:
   reset=r.random(N)<d; z[reset]=r.random(N)[reset]<.25; a=.1 if wrong else d; p=(1-a)*p+a*.25
  flips=r.random((B,N))<n; seen=np.zeros(N,bool)
  for j in range(B):
   h=n+(1-2*n)*p; plus=p*(1-n)/h; minus=p*n/(1-h)
   order=np.argsort(-p); c=np.full(N,p[order[k-1]]); c[order[:k]]=p[order[k]]
   v=np.maximum(0,h*np.maximum(plus,c)+(1-h)*np.maximum(minus,c)-np.maximum(p,c)); u=4*p*(1-p)
   if w=='random': score=np.zeros(N)
   elif w=='positive': score=p.copy()
   else: score=w*v/max(v.max(),1e-12)+(1-w)*u
   score[seen]=-np.inf; i=np.argmax(score+q.random(N)*1e-10); seen[i]=True; p[i]=plus[i] if z[i]^flips[j,i] else minus[i]
   if j+1 in (8,16,24): rows.append((seed,d,n,k,wrong,str(w),ep,j+1,z[np.argsort(-p)[:k]].mean(),np.mean((p-z)**2),np.mean((p>=.5)==z)))
 return rows
cols=['seed','drift','noise','k','wrong','method','episode','budget','utility','brier','accuracy']
if __name__=='__main__':
 start=time.perf_counter(); dev=[]
 for w in weights:
  for s in range(5000,5012):
   for d,n in [(.1,.1),(.35,.2)]: dev+=run(s,d,n,15,w)
 D=pd.DataFrame(dev,columns=cols); scores=D[D.budget==24].groupby('method').utility.mean(); chosen=float(scores.idxmax()); print('development',scores.to_dict(),'selected',chosen,'seconds',time.perf_counter()-start)
 rows=[]; times={}; methods=['random','positive',0.,.5,1.,'selected']
 for m in methods:
  ts=time.perf_counter()
  for s in range(6000,6032):
   for d,n,k,wrong in [(.1,.1,15,False),(.35,.2,15,False),(.7,.3,15,False),(.7,.3,5,True),(.1,.1,30,False)]:
    a=run(s,d,n,k,chosen if m=='selected' else m,wrong); rows.extend([x[:5]+(str(m),)+x[6:] for x in a])
  times[str(m)]=time.perf_counter()-ts
 F=pd.DataFrame(rows,columns=cols); F.to_csv(Path(__file__).with_name('genesis_054_raw.csv'),index=False); D.to_csv(Path(__file__).with_name('genesis_054_dev.csv'),index=False)
 print(F[F.budget==24].groupby(['drift','k','wrong','method'])[['utility','brier','accuracy']].mean().round(4).to_string()); print('checkpoints',F.groupby(['method','budget']).utility.mean().round(4).to_string())
 for key,g in F[F.budget==24].groupby(['drift','k','wrong']):
  p=g.groupby(['seed','method']).utility.mean().unstack(); v=p.selected-p['1.0']; h=t.ppf(.975,31)*v.std(ddof=1)/np.sqrt(32); print('selected vs VOI',key,np.round([v.mean(),v.mean()-h,v.mean()+h],4))
 print('times',times,'total',time.perf_counter()-start,'observations',len(F)*8+len(D)*8)
