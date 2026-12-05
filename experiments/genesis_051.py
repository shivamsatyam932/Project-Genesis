import numpy as np, pandas as pd, time
from sklearn.linear_model import LogisticRegression
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); N=120; K=30; B=24; E=12
# Binary hidden relationships; noisy probes with known reliability.
def sequence(seed, drift, noise):
 r=np.random.default_rng(seed); z=np.zeros(N,bool); z[r.choice(N,K,False)]=1
 for ep in range(E):
  if ep:
   k=round(K*drift); a=r.choice(np.flatnonzero(z),k,False); b=r.choice(np.flatnonzero(~z),k,False); z[a]=0;z[b]=1
  yield z.copy(),r.random(N)<noise

def run(seed,drift,noise,method,model=None,collect=False):
 r=np.random.default_rng(seed+900000); score=np.zeros(N); age=np.full(N,12.); rows=[]; X=[]; Y=[]
 for ep,(z,flip) in enumerate(sequence(seed,drift,noise)):
  age+=1; f=np.column_stack([score,age,score*np.exp(-age/3),np.full(N,noise)])
  if method=='learned': rank=model.predict_proba(f)[:,1]
  elif method=='decay':rank=score*np.exp(-age/3)
  elif method=='fixed':rank=score
  else:rank=np.zeros(N)
  order=np.argsort(-(rank+r.random(N)*1e-7)); chosen=np.r_[order[:12],r.choice(order[12:],12,False)] if method!='scratch' else r.choice(N,B,False)
  obs=z[chosen]^flip[chosen]; hits=0
  for j,(i,o) in enumerate(zip(chosen,obs),1):
   hits+=int(z[i]); score[i]=.65*score[i]+(1 if o else -1);age[i]=0
   if j in (8,16,24):
    pred=np.argsort(-(score*np.exp(-age/3)+r.random(N)*1e-7))[:K]
    rows.append((seed,drift,noise,method,ep,j,hits/j,z[pred].mean()))
  if collect:X.extend(f[chosen]);Y.extend(obs.astype(int))
 return rows,X,Y
X=[];Y=[]
for s in range(80):
 _,x,y=run(s,.1 if s%2 else .35,.1 if s%3 else .2,'fixed',collect=True);X.extend(x);Y.extend(y)
model=LogisticRegression(max_iter=200).fit(X,Y); train_time=time.perf_counter()-start
rows=[]; times={}
for method in ['scratch','fixed','decay','learned']:
 ts=time.perf_counter()
 for s in range(1000,1032):
  for d,n in [(.1,.1),(.35,.2),(.7,.3),(1.,.3)]:rows.extend(run(s,d,n,method,model)[0])
 times[method]=time.perf_counter()-ts
D=pd.DataFrame(rows,columns=['seed','drift','noise','method','episode','budget','probe_precision','top30_recall']);D.to_csv(Path(__file__).with_name('genesis_051_raw.csv'),index=False)
F=D[D.budget==24];print(F.groupby(['drift','method'])[['probe_precision','top30_recall']].mean().round(4));print(D.groupby(['method','budget'])[['probe_precision','top30_recall']].mean().round(4));
for d in F.drift.unique():
 p=F[F.drift==d].groupby(['seed','method']).probe_precision.mean().unstack();v=p.learned-p.decay;print('learned-decay',d,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,31)*v.std(ddof=1)/np.sqrt(32))
print('training probes',len(Y),'test probes',len(F)*B,'training seconds',train_time,'test seconds',times,'total',time.perf_counter()-start)
