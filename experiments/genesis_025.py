import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestRegressor
from scipy.special import expit
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16; rows=[]
for seed in range(12):
 r=np.random.default_rng(2500+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=2500+seed); m,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=2500+seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=2500+seed,early_stopping=True).fit(X[a],y[a])
 def task(pool,sh,k):
  c=r.choice(10,2,replace=False); ix=np.concatenate([r.choice(pool[y[pool]==j],24,replace=False) for j in c]); z=X[ix].copy()
  if sh=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
  if sh=='mask': z[:,r.choice(64,24,replace=False)]=0
  if sh=='dim': z*=.25
  if sh=='invert': z=1-z
  if sh=='rotate': z=np.rot90(z.reshape(-1,8,8),1,axes=(1,2)).reshape(-1,64)
  h=np.c_[np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]),np.ones(48)]; lab=np.repeat([0,1],24); s=np.r_[0:k,24:24+k]; q=np.r_[8:24,32:48]; w=np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]]; H=h[s]; l=lab[s]; Q=h[q]; v=lab[q]; zz=H@w; g=H.T@(expit(zz)-l)/len(l); f=[np.mean(np.logaddexp(0,zz)-l*zz),np.mean((zz>0)!=l),np.linalg.norm(g),np.mean(abs(zz)),k]; out=[]
  for n in range(25):
   if n in (4,12,20):
    zz=Q@w; out.append([np.mean((zz>0)==v),np.mean(np.logaddexp(0,zz)-v*zz)])
   if n<20: w-=.3*(H.T@(expit(H@w)-l)/len(l)+.01*w)
  return f,np.array(out)
 def batch(pool,shifts,n):
  ds=[task(pool,shifts[i%len(shifts)],(2,4,8)[(i//len(shifts))%3]) for i in range(n)]; return np.array([d[0] for d in ds]),np.array([d[1] for d in ds])
 F,M=batch(m,['clean','noise','mask','dim'],240); models={n:RandomForestRegressor(n_estimators=24,max_depth=3,random_state=seed,n_jobs=1).fit(F[:n],M[:n,0,1]-M[:n,2,1]) for n in (60,240)}
 for mix,shifts in [('mixed',['clean','noise','mask','dim','invert','rotate']),('unseen',['invert','rotate'])]:
  for k in (2,4,8):
   for rep in range(5):
    ds=[task(t,shifts[i%len(shifts)],k) for i in range(24)]; f=np.array([d[0] for d in ds]); z=np.array([d[1] for d in ds]);
    scores={'random':r.random(24),'loss':f[:,0],'gradient':f[:,2],**{str(n):model.predict(f) for n,model in models.items()}}
    alloc={'uniform':np.ones(24,dtype=int)}
    for name,score in scores.items():
     idx=np.argsort(score,kind='stable'); u=np.ones(24,dtype=int);u[idx[:12]]=0;u[idx[12:]]=2;alloc[name]=u
    for name,u in alloc.items():
     assert np.array([4,12,20])[u].sum()==288
     for i,(acc,loss) in enumerate(z[np.arange(24),u]): rows.append((seed,mix,k*2,rep,shifts[i%len(shifts)],name,acc,loss,[4,12,20][u[i]]))
D=pd.DataFrame(rows,columns=['seed','mix','examples','batch','shift','method','acc','loss','updates']);D.to_csv(Path(__file__).with_name('genesis_025_raw.csv'),index=False)
print(D.groupby(['mix','method'])[['acc','loss','updates']].mean());print(D.groupby(['examples','method']).acc.mean().unstack());print(D.groupby(['shift','method']).acc.mean().unstack());p=D.groupby(['seed','method']).acc.mean().unstack();
for name in p:
 d=p[name]-p.uniform;print(name,'paired delta',d.mean(),'SE',d.std(ddof=1)/np.sqrt(len(d)))
print('rows',len(D),'runtime',time.perf_counter()-start)
