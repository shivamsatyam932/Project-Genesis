import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from scipy.special import expit
from scipy.stats import t as student
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16; rows=[]
for seed in range(12):
 r=np.random.default_rng(2700+seed); a,t=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=2700+seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=2700+seed,early_stopping=True).fit(X[a],y[a])
 for mix,shifts in [('mixed',['clean','noise','mask','dim','invert','rotate']),('unseen',['invert','rotate']),('challenge',['shift','permute'])]:
  for k in (2,4,8):
   for rep in range(4):
    H=[];Q=[];W=[]; labels=np.repeat([0,1],k); v=np.repeat([0,1],16)
    for i in range(24):
     c=r.choice(10,2,replace=False); ix=np.concatenate([r.choice(t[y[t]==j],24,replace=False) for j in c]); z=X[ix].copy(); sh=shifts[i%len(shifts)]
     if sh=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
     if sh=='mask': z[:,r.choice(64,24,replace=False)]=0
     if sh=='dim': z*=.25
     if sh=='invert': z=1-z
     if sh=='rotate': z=np.rot90(z.reshape(-1,8,8),1,axes=(1,2)).reshape(-1,64)
     if sh=='shift': z=np.roll(z.reshape(-1,8,8),2,axis=2).reshape(-1,64)
     if sh=='permute': z=z[:,r.permutation(64)]
     h=np.c_[np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]),np.ones(48)]; H.append(h[np.r_[0:k,24:24+k]]); Q.append(h[np.r_[8:24,32:48]]); W.append(np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]])
    H,Q,W=map(np.array,(H,Q,W)); allix=np.arange(24); tr=np.r_[0:k//2,k:k+k//2]; va=np.r_[k//2:k,k+k//2:2*k]
    for method in r.permutation(['uniform','initial','progress','split_train','split_val','split_blend','split_uniform']):
     ts=time.perf_counter(); w=W.copy(); n=np.zeros(24,int); train=tr if method.startswith('split') else np.arange(2*k)
     def loss(ix,cols):
      z=np.einsum('ijk,ik->ij',H[ix][:,cols],w[ix]); return np.mean(np.logaddexp(0,z)-labels[cols]*z,axis=1)
     def step(ix,count):
      for _ in range(count):
       h=H[ix][:,train]; z=np.einsum('ijk,ik->ij',h,w[ix]); w[ix]-=.3*(np.einsum('ijk,ij->ik',h,expit(z)-labels[train])/len(train)+.01*w[ix]); n[ix]+=1
     def score(ix):
      if method=='split_val': return loss(ix,va)
      if method=='split_blend': return .5*(loss(ix,va)+loss(ix,train))
      return loss(ix,train)
     initial=score(allix); step(allix,4); gain=initial-score(allix)
     if method in ['uniform','split_uniform']: step(allix,8)
     elif method=='initial': step(np.argsort(initial)[-12:],16)
     else:
      for _ in range(8):
       ix=np.argsort(np.where(n<20,gain,-np.inf))[-6:]; before=score(ix);step(ix,4);gain[ix]=before-score(ix)
     assert n.sum()==288 and n.max()<=20
     elapsed=time.perf_counter()-ts; z=np.einsum('ijk,ik->ij',Q,w); acc=np.mean((z>0)==v,axis=1); ll=np.mean(np.logaddexp(0,z)-v*z,axis=1)
     for i in range(24): rows.append((seed,mix,k*2,rep,shifts[i%len(shifts)],method,acc[i],ll[i],n[i],elapsed/24,n[i]*len(train)))
D=pd.DataFrame(rows,columns=['seed','mix','examples','batch','shift','method','acc','loss','updates','seconds','gradient_examples']);D.to_csv(Path(__file__).with_name('genesis_027_raw.csv'),index=False)
print(D.groupby(['mix','method'])[['acc','loss','updates','seconds','gradient_examples']].mean().to_string());print('overall',D.groupby('method')[['acc','loss','seconds','gradient_examples']].mean().to_string());print(D.groupby(['examples','method']).acc.mean().unstack().to_string())
for mix,g in D.groupby('mix'):
 p=g.groupby(['seed','method']).acc.mean().unstack();print(mix)
 for name,base in [('split_val','split_train'),('split_blend','split_train'),('split_val','uniform'),('initial','uniform')]:
  d=(p[name]-p[base])*100; se=d.std(ddof=1)/np.sqrt(len(d)); print(name,base,'delta',d.mean(),'CI',d.mean()+np.array([-1,1])*student.ppf(.975,11)*se)
print('rows',len(D),'runtime',time.perf_counter()-start)
