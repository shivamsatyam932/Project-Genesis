import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16
rates=np.array([.03,.15,.6,2.4]); rows=[]; traces=[]; costs=[]
manual=np.array([.1,1,0,3,2]); B=48
for seed in range(12):
 r=np.random.default_rng(4100+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=4100+seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=4100+seed)
 net=LogisticRegression(max_iter=300).fit(X[a],y[a]); W=np.c_[net.coef_,net.intercept_]
 def bank(pool,n,regimes):
  out=[]
  for j in range(n):
   k=[2,8][j%2]; regime=int(r.choice(regimes)); c=r.choice(10,2,False); ix=np.stack([r.choice(pool[y[pool]==i],k+16,False) for i in c]); z=X[ix].copy()
   if regime==1:z=1-z
   if regime==2:z=np.roll(z.reshape(2,k+16,8,8),2,axis=-1).reshape(z.shape)
   if regime==3:z=np.clip(z+r.normal(0,.35,z.shape),0,1)
   if regime==4:z=np.roll(z.reshape(2,k+16,8,8),2,axis=-2).reshape(z.shape)
   z=np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1);h=z[:,:k].reshape(-1,65); l=np.repeat([0,1],k);q=z[:,k:].reshape(-1,65);v=np.repeat([0,1],16);w0=W[c[1]]-W[c[0]]; s=h@w0; f=np.log1p(np.mean(np.logaddexp(0,s)-l*s)); losses=[];acc=[]
   for lr in rates:
    w=w0.copy()
    for _ in range(12):w-=lr*(h.T@(expit(h@w)-l)/len(l)+.01*w)
    s=q@w;losses.append(np.mean(np.logaddexp(0,s)-v*s));acc.append(np.mean((s>0)==v))
   out.append([f,k*2,regime,*losses,*acc])
  return np.array(out)
 # Three source search episodes and one target episode; target audit never used in search.
 banks=[bank(m,120,z) for z in [[0,1],[1,2],[0,2],[3,4]]]
 audits=[bank(e,160,z) for z in [[0,1],[1,2],[0,2],[3,4]]]
 def arms(g,d):return g[2:].astype(int)[np.searchsorted(g[:2],d[:,0],side='right')]
 def score(g,d):return d[np.arange(len(d)),3+arms(g,d)].mean()
 def randomg(r):return np.r_[np.sort(r.uniform(0,2,2)),r.integers(4,size=3)]
 def mutate(g,op,r):
  g=g.copy()
  if op==3:return randomg(r)
  if op==2:g[2+r.integers(3)]=r.integers(4)
  else:
   j=r.integers(2);g[j]=np.clip(g[j]+r.normal(0,[.08,.5][op]),0,2);g[:2]=np.sort(g[:2])
  return g
 for method in ['carry','reset','uniform','random']:
  rng=np.random.default_rng(5100+seed); ts=time.perf_counter(); sums=np.zeros(4); counts=np.zeros(4)
  for ep,(d,audit) in enumerate(zip(banks,audits)):
   if method=='reset':sums[:]=0;counts[:]=0
   best=manual.copy(); val=score(best,d)
   for i in range(1,B):
    if method in ['carry','reset']:
     op=int(np.argmax(sums/(counts+1)+.03*np.sqrt(np.log(2+counts.sum())/(counts+1))))
    else:op=3 if method=='random' else int(rng.integers(4))
    g=mutate(best,op,rng); s=score(g,d); reward=max(0,val-s)
    sums[op]+=reward;counts[op]+=1
    if s<val:best=g;val=s
    if i+1 in [8,16,32,48]:traces.append((seed,method,ep,i+1,score(best,audit)))
   ar=arms(best,audit)
   for j in range(len(audit)):rows.append((seed,method,ep,int(audit[j,1]),audit[j,3+ar[j]],audit[j,7+ar[j]]))
  costs.append((seed,method,time.perf_counter()-ts))
 for method,g in [('manual',manual)]+[(f'fixed{lr}',np.r_[.1,1,i,i,i]) for i,lr in enumerate(rates)]:
  for ep,audit in enumerate(audits):
   ar=arms(g,audit)
   for j in range(len(audit)):rows.append((seed,method,ep,int(audit[j,1]),audit[j,3+ar[j]],audit[j,7+ar[j]]))
D=pd.DataFrame(rows,columns=['seed','method','episode','examples','loss','acc']);T=pd.DataFrame(traces,columns=['seed','method','episode','budget','loss']);D.to_csv(Path(__file__).with_name('genesis_041_raw.csv'),index=False);T.to_csv(Path(__file__).with_name('genesis_041_trace.csv'),index=False)
D['split']=np.where(D.episode==3,'target','source');print(D.groupby(['split','method'])[['loss','acc']].mean());print(D[D.episode==3].groupby(['method','examples']).acc.mean().unstack());print(T[T.episode==3].groupby(['method','budget']).loss.mean().unstack());P=D[D.episode==3].groupby(['seed','method']).loss.mean().unstack()
for p in ['reset','uniform','random','manual','fixed2.4']:
 d=P.carry-P[p];print('carry minus',p,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12))
print('search seconds',pd.DataFrame(costs,columns=['seed','method','seconds']).groupby('method').seconds.sum());print('rows',len(D),'gradient updates',12*4*280*4*12,'runtime',time.perf_counter()-start)
