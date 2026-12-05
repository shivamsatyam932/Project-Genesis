import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeRegressor
from scipy.special import expit
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16; rows=[]; gates=[]
actions=[(0,0)]+[(r,n) for r in (.03,.1,.3,1.) for n in (4,8,12)]
# Objective fixed before evaluation: log loss + error + 0.005 per gradient update.
for seed in range(8):
 r=np.random.default_rng(2400+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=2400+seed); m,b=train_test_split(b,test_size=2/3,stratify=y[b],random_state=2400+seed); v,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=2400+seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=seed+24,early_stopping=True).fit(X[a],y[a])
 def task(pool,shift,k):
  c=r.choice(10,2,replace=False); ix=np.concatenate([r.choice(pool[y[pool]==j],24,replace=False) for j in c]); z=X[ix].copy()
  if shift=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
  if shift=='mask': z[:,r.choice(64,24,replace=False)]=0
  if shift=='dim': z*=.25
  if shift=='invert': z=1-z
  if shift=='rotate': z=np.rot90(z.reshape(-1,8,8),1,axes=(1,2)).reshape(-1,64)
  h=np.c_[np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]),np.ones(48)]; lab=np.repeat([0,1],24); s=np.r_[0:k,24:24+k]; q=np.r_[8:24,32:48]; w=np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]]; return h[s],lab[s],h[q],lab[q],w
 def evaluate(d):
  h,l,q,v,w=d; z=h@w; g=h.T@(expit(z)-l)/len(l); f=[np.mean(np.logaddexp(0,z)-l*z),np.mean((z>0)!=l),np.linalg.norm(g),np.mean(abs(z))]; out=[]
  for lr,n in actions:
   u=w.copy()
   for _ in range(n): u-=lr*(h.T@(expit(h@u)-l)/len(l)+.01*u)
   z=q@u; acc=np.mean((z>0)==v); loss=np.mean(np.logaddexp(0,z)-v*z); out.append([acc,loss,n,loss+1-acc+.005*n])
  return f,np.array(out)
 def batch(pool,shifts,n):
  z=[evaluate(task(pool,shifts[i%len(shifts)],(2,4,8)[(i//len(shifts))%3])) for i in range(n)]; return np.array([x[0] for x in z]),np.array([x[1] for x in z])
 F,M=batch(m,['clean','noise'],120); tests={ (sh,k):[evaluate(task(t,sh,k)) for _ in range(12)] for sh in ['clean','noise','mask','dim','invert','rotate'] for k in (2,4,8)}
 fixed=actions.index((.3,12)); inc={name:lambda f,i=fixed:np.full(len(f),i) for name in ['lossgate','costgate']}
 for n in (30,60,90,120):
  tree=DecisionTreeRegressor(max_depth=2,min_samples_leaf=8,random_state=seed).fit(F[:n],M[:n,:,3]); cand=lambda f:tree.predict(f).argmin(1); glob=M[:n,:,3].mean(0).argmin(); vf,vm=batch(v,['clean','noise','mask','dim'],60); ix=np.arange(len(vf)); ci=cand(vf)
  for name,col in [('lossgate',1),('costgate',3)]:
   d=vm[ix,ci,col]-vm[ix,inc[name](vf),col]; accept=d.mean()+1.96*d.std(ddof=1)/np.sqrt(len(d))<0
   if accept:
    model=tree; inc[name]=lambda f,model=model:model.predict(f).argmin(1)
   gates.append((seed,n,name,accept))
  methods={'fixed':lambda f:np.full(len(f),fixed),'global':lambda f:np.full(len(f),glob),'latest':cand,**inc}
  for (sh,k),ds in tests.items():
   f=np.array([x[0] for x in ds]); z=np.array([x[1] for x in ds]);
   for name,fn in methods.items():
    for vals in z[np.arange(len(f)),fn(f)]: rows.append((seed,n,sh,k*2,name,*vals))
D=pd.DataFrame(rows,columns=['seed','n','shift','examples','method','acc','loss','updates','cost']); G=pd.DataFrame(gates,columns=['seed','n','gate','accept']); D.to_csv(Path(__file__).with_name('genesis_024_raw.csv'),index=False); G.to_csv(Path(__file__).with_name('genesis_024_gates.csv'),index=False)
print(D.groupby(['n','method'])[['acc','loss','updates','cost']].mean().to_string()); E=D[D.n==120]; print(E.groupby(['shift','method']).acc.mean().unstack()); print(E.groupby(['examples','method']).acc.mean().unstack()); print(G.groupby('gate').accept.sum()); p=E.groupby(['seed','method']).cost.mean().unstack();
for b in ['fixed','global','latest','lossgate']:
 d=p.costgate-p[b]; print('paired costgate minus',b,d.mean(),d.std(ddof=1)/np.sqrt(8))
print('runtime',time.perf_counter()-start)
