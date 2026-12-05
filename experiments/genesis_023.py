import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeRegressor
from scipy.special import expit
from pathlib import Path
X,y=load_digits(return_X_y=True); X=X/16
rates=np.array([0,.01,.1,.3,1.]); rows=[]; logs=[]; start=time.perf_counter()
for seed in range(8):
 r=np.random.default_rng(2300+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=2300+seed); m,b=train_test_split(b,test_size=2/3,stratify=y[b],random_state=2300+seed); v,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=2300+seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=seed,early_stopping=True).fit(X[a],y[a])
 def task(pool,shift,k):
  c=r.choice(10,2,replace=False); ix=np.concatenate([r.choice(pool[y[pool]==j],24,replace=False) for j in c]); z=X[ix].copy()
  if shift=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
  if shift=='mask': z[:,r.choice(64,24,replace=False)]=0
  if shift=='invert': z=1-z
  if shift=='rotate': z=np.rot90(z.reshape(-1,8,8),1,axes=(1,2)).reshape(-1,64)
  if shift=='dim': z=z*.25
  h=np.c_[np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]),np.ones(48)]; lab=np.repeat([0,1],24); sup=np.r_[0:k,24:24+k]; q=np.r_[8:24,32:48]; w=np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]]; return h[sup],lab[sup],h[q],lab[q],w
 def feat(d):
  h,l,q,v,w=d; z=h@w; g=h.T@(expit(z)-l)/len(l); return [np.mean(np.logaddexp(0,z)-l*z),np.mean((z>0)!=l),np.linalg.norm(g),np.mean(abs(z))]
 def run(d,lr):
  h,l,q,v,w=d; w=w.copy()
  for i in range(12 if lr else 0): w-=lr*(h.T@(expit(h@w)-l)/len(l)+.01*w)
  z=q@w; return np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z)
 def compile_tree(model):
  tr=model.tree_
  def node(i):
   if tr.children_left[i]<0:
    rate=float(rates[tr.value[i].ravel().argmin()]); return lambda f:rate
   a,b=node(tr.children_left[i]),node(tr.children_right[i]); j=int(tr.feature[i]); v=float(tr.threshold[i]); return lambda f:a(f) if np.float32(f[j])<=v else b(f)
  return node(0)
 tick=time.perf_counter(); meta=[task(m,['clean','noise'][i%2],(2,4,8)[i%3]) for i in range(120)]; f=np.array([feat(d) for d in meta]); scores=np.array([[run(d,k)[1] for k in rates] for d in meta]); train_time=time.perf_counter()-tick
 # Two gates: familiar validation and diverse validation; identical validation task counts.
 vals={name:[task(v,shifts[i%len(shifts)],(2,4,8)[i%3]) for i in range(60)] for name,shifts in [('familiar',['clean','noise']),('diverse',['clean','noise','mask','dim'])]}
 incumbent={name:lambda f:.3 for name in vals}; accepted={name:0 for name in vals}; tests=[(sh,k,j,task(t,sh,k)) for sh in ['clean','noise','mask','dim','invert','rotate'] for k in (2,4,8) for j in range(12)]
 for n in (30,60,90,120):
  tick=time.perf_counter(); model=DecisionTreeRegressor(max_depth=2,min_samples_leaf=8,random_state=seed).fit(f[:n],scores[:n]); cand=compile_tree(model); glob=float(rates[scores[:n].mean(0).argmin()]); fit_time=time.perf_counter()-tick
  for name,ds in vals.items():
   tick=time.perf_counter(); delta=np.array([run(d,cand(feat(d)))[1]-run(d,incumbent[name](feat(d)))[1] for d in ds]); accept=delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(len(ds))<0
   if accept: incumbent[name]=cand; accepted[name]+=1
   logs.append((seed,n,name,accept,delta.mean(),time.perf_counter()-tick,fit_time,train_time))
  methods={'fixed':lambda f:.3,'global':lambda f:glob,'latest':cand,**incumbent}
  for sh,k,j,d in tests:
   for name in r.permutation(list(methods)):
    tick=time.perf_counter(); lr=methods[name](feat(d) if name not in ('fixed','global') else None); acc,loss=run(d,lr); rows.append((seed,n,sh,k,j,name,acc,loss,time.perf_counter()-tick,12 if lr else 0))
D=pd.DataFrame(rows,columns=['seed','n','shift','k','task','method','acc','loss','seconds','updates']); L=pd.DataFrame(logs,columns=['seed','n','gate','accept','delta','gate_seconds','fit_seconds','acquisition_seconds']); D.to_csv(Path(__file__).with_name('genesis_023_raw.csv'),index=False); L.to_csv(Path(__file__).with_name('genesis_023_gates.csv'),index=False)
print(D.groupby(['n','method'])[['acc','loss','seconds','updates']].mean().to_string()); E=D[D.n==120]; print(E.groupby(['shift','method']).acc.mean().unstack()); print(E.groupby(['k','method']).acc.mean().unstack()); print(L.groupby('gate')[['accept','gate_seconds','fit_seconds','acquisition_seconds']].mean()); p=E.groupby(['seed','method']).acc.mean().unstack();
for a in ['familiar','diverse']:
 for b in ['latest','fixed','global']:
  d=p[a]-p[b]; print('paired',a,b,d.mean(),d.std(ddof=1)/np.sqrt(8))
print('runtime',time.perf_counter()-start)
