import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestRegressor
from scipy.special import expit
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16
methods=['uniform','initial','progress','alignment']; rows=[]; traincost=[]
for seed in range(12):
 r=np.random.default_rng(2900+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=2900+seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=2900+seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=2900+seed,early_stopping=True).fit(X[a],y[a])
 def batch(pool,shifts,k):
  H=[];Q=[];W=[]; labels=np.repeat([0,1],k); v=np.repeat([0,1],12)
  for i in range(24):
   c=r.choice(10,2,replace=False); ix=np.concatenate([r.choice(pool[y[pool]==j],20,replace=False) for j in c]); z=X[ix].copy(); sh=r.choice(shifts)
   if sh=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
   if sh=='mask': z[:,r.choice(64,24,replace=False)]=0
   if sh=='dim': z*=.25
   if sh=='invert': z=1-z
   if sh=='rotate': z=np.rot90(z.reshape(-1,8,8),1,axes=(1,2)).reshape(-1,64)
   if sh=='shift': z=np.roll(z.reshape(-1,8,8),2,axis=2).reshape(-1,64)
   if sh=='permute': z=z[:,r.permutation(64)]
   h=np.c_[np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]),np.ones(40)]; H.append(h[np.r_[0:k,20:20+k]]); Q.append(h[np.r_[8:20,28:40]]); W.append(np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]])
  H,Q,W=map(np.array,(H,Q,W)); allix=np.arange(24); tr=np.r_[0:k//2,k:k+k//2]; va=np.r_[k//2:k,k+k//2:2*k]
  def loss(w,ix):
   z=np.einsum('ijk,ik->ij',H[ix],w[ix]); return np.mean(np.logaddexp(0,z)-labels*z,axis=1)
  def align(w,ix):
   h=H[ix]; err=expit(np.einsum('ijk,ik->ij',h,w[ix]))-labels; g=np.einsum('ijk,ij->ik',h[:,tr],err[:,tr]); j=np.einsum('ijk,ij->ik',h[:,va],err[:,va]); return np.sum(g*j,axis=1)/(np.linalg.norm(g,axis=1)*np.linalg.norm(j,axis=1)+1e-12)
  def step(w,ix,count,n):
   for _ in range(count):
    h=H[ix]; z=np.einsum('ijk,ik->ij',h,w[ix]); w[ix]-=.3*(np.einsum('ijk,ij->ik',h,expit(z)-labels)/(2*k)+.01*w[ix]); n[ix]+=1
  ts=time.perf_counter(); initial=loss(W,allix); w0=W.copy(); n0=np.zeros(24,int);step(w0,allix,4,n0); gain=initial-loss(w0,allix); al=align(w0,allix); feat=np.r_[k,np.array([np.quantile(x,[0,.25,.5,.75,1]) for x in (initial,gain,al)]).flatten()]; ft=time.perf_counter()-ts
  out={}
  for method in r.permutation(methods):
   ts=time.perf_counter(); w=w0.copy(); n=n0.copy(); g=gain.copy(); aa=al.copy()
   if method=='uniform':step(w,allix,8,n)
   elif method=='initial':step(w,np.argsort(initial)[-12:],16,n)
   else:
    for _ in range(8):
     ix=np.argsort(np.where(n<20,g if method=='progress' else aa,-np.inf))[-6:]; before=loss(w,ix);step(w,ix,4,n);g[ix]=before-loss(w,ix)
     if method=='alignment':aa[ix]=align(w,ix)
   assert n.sum()==288 and n.max()<=20
   elapsed=time.perf_counter()-ts+ft; z=np.einsum('ijk,ik->ij',Q,w);out[method]=(np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z),elapsed)
  return feat,out
 F=[];Y=[]; familiar=['clean','noise','mask','dim']; ts=time.perf_counter()
 for j in range(90):
  f,o=batch(m,familiar,2**(1+j%3));F.append(f);Y.append([o[x][1] for x in methods])
 F=np.array(F);Y=np.array(Y); fixed=methods[np.argmin(Y.mean(0))]; models=[]
 for count in (30,90):
  model=RandomForestRegressor(n_estimators=32,min_samples_leaf=5,random_state=seed,n_jobs=1).fit(F[:count],Y[:count]);models.append(model)
 traincost.append(time.perf_counter()-ts)
 lo,hi=np.quantile(F,[.01,.99],axis=0); span=np.maximum(hi-lo,1e-6)
 for group,shifts in [('familiar',familiar),('mixed',familiar+['invert','rotate']),('unseen',['invert','rotate']),('challenge',['shift','permute'])]:
  for k in (2,4,8):
   for rep in range(5):
    f,o=batch(e,shifts,k); ts=time.perf_counter(); p=models[0].predict(f[None])[0]; dt30=time.perf_counter()-ts;ts=time.perf_counter();q=models[1].predict(f[None])[0]; dt90=time.perf_counter()-ts;ts=time.perf_counter();ood=np.any((f<lo-.25*span)|(f>hi+.25*span)); safe='uniform' if ood else methods[np.argmin(q)]; ds=time.perf_counter()-ts
    choices={x:(x,0) for x in methods};choices.update(fixed=(fixed,0),random=(r.choice(methods),0),learn30=(methods[np.argmin(p)],dt30),learn90=(methods[np.argmin(q)],dt90),safe=(safe,dt90+ds),oracle=(min(o,key=lambda x:o[x][1]),0))
    for name,(choice,extra) in choices.items():
     acc,loss,elapsed=o[choice];rows.append((seed,group,k*2,rep,name,choice,acc,loss,elapsed+extra,ood))
D=pd.DataFrame(rows,columns=['seed','group','examples','rep','method','choice','acc','loss','seconds','ood']);D.to_csv(Path(__file__).with_name('genesis_029_raw.csv'),index=False)
print(D.groupby('method')[['acc','loss','seconds']].mean().to_string());print(D.groupby(['group','method']).loss.mean().unstack().to_string());print(D.groupby(['group','method']).acc.mean().unstack().to_string());print(D.groupby(['examples','method']).acc.mean().unstack().to_string());print('OOD',D.groupby('group').ood.mean());print('choices',D[D.method=='learn90'].choice.value_counts());print('training seconds mean',np.mean(traincost));
p=D.groupby(['seed','method']).loss.mean().unstack();d=p.learn90-p.fixed;print('loss diff learn90-fixed',d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12));print('rows',len(D),'runtime',time.perf_counter()-start)
