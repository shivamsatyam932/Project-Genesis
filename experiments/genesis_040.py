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
# Genome: two ordered loss thresholds, three rate indices. All searches get 64 evaluations.
manual=np.array([.1,1,0,3,2]); default=np.array([.1,1,2,2,2]); B=64
for seed in range(12):
 r=np.random.default_rng(4000+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=4000+seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=4000+seed)
 net=LogisticRegression(max_iter=300).fit(X[a],y[a]); W=np.c_[net.coef_,net.intercept_]
 def bank(pool,n,transfer=False):
  out=[]
  for j in range(n):
   k=[2,8][j%2]; regime=int(r.integers(3)) if not transfer else int(r.integers(3,5)); c=r.choice(10,2,False); ix=np.stack([r.choice(pool[y[pool]==i],k+16,False) for i in c]); z=X[ix].copy()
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
 train=bank(m,240); audit=bank(e,360); transfer=bank(e,360,True)
 def arms(g,d):return g[2:].astype(int)[np.searchsorted(g[:2],d[:,0],side='right')]
 def score(g,d):return d[np.arange(len(d)),3+arms(g,d)].mean()
 def randomg(r):return np.r_[np.sort(r.uniform(0,2,2)),r.integers(4,size=3)]
 for method in ['evolution','random','grid']:
  rng=np.random.default_rng(5000+seed); ts=time.perf_counter(); best=None; val=np.inf
  for i in range(B):
   if i==0:g=default.copy()
   elif i==1:g=manual.copy()
   elif method=='random':g=randomg(rng)
   elif method=='grid':
    # 62 evenly spaced points in the 3*3*64 discrete rule grid, shuffled deterministically
    if i==2:
     import itertools
     grid=np.array([(*sorted([a,b]),*c) for a,b in itertools.product([.1,.6,1.2],repeat=2) for c in itertools.product(range(4),repeat=3)]); grid=grid[rng.permutation(len(grid))[:62]]
    g=grid[i-2]
   else:
    g=best.copy(); j=int(rng.integers(5));g[j]=np.clip(g[j]+rng.normal(0,.25),0,2) if j<2 else rng.integers(4);g[:2]=np.sort(g[:2]);
    if i%8==0:g=randomg(rng)
   s=score(g,train)
   if s<val:best=g.copy();val=s
   if i in [1,7,15,31,63]:traces.append((seed,method,i+1,val,score(best,audit),score(best,transfer)))
  costs.append((seed,method,time.perf_counter()-ts));
  for name,d in [('audit',audit),('transfer',transfer)]:
   ar=arms(best,d)
   for j in range(len(d)):rows.append((seed,method,name,int(d[j,1]),int(d[j,2]),d[j,3+ar[j]],d[j,7+ar[j]]))
 for method,g in [('manual',manual)]+[(f'fixed{lr}',np.r_[.1,1,i,i,i]) for i,lr in enumerate(rates)]:
  for name,d in [('audit',audit),('transfer',transfer)]:
   ar=arms(g,d)
   for j in range(len(d)):rows.append((seed,method,name,int(d[j,1]),int(d[j,2]),d[j,3+ar[j]],d[j,7+ar[j]]))
D=pd.DataFrame(rows,columns=['seed','method','split','examples','regime','loss','acc']); T=pd.DataFrame(traces,columns=['seed','method','evaluations','train_loss','audit_loss','transfer_loss']); D.to_csv(Path(__file__).with_name('genesis_040_raw.csv'),index=False);T.to_csv(Path(__file__).with_name('genesis_040_trace.csv'),index=False)
print(D.groupby(['split','method'])[['loss','acc']].mean().to_string());print(D[D.split=='audit'].groupby(['method','examples']).acc.mean().unstack());print(T.groupby(['method','evaluations'])[['train_loss','audit_loss','transfer_loss']].mean());P=D[D.split=='audit'].groupby(['seed','method']).loss.mean().unstack()
for p in ['random','grid','manual','fixed0.6']:
 d=P.evolution-P[p];print('evolution minus',p,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12))
print('search seconds',pd.DataFrame(costs,columns=['seed','method','seconds']).groupby('method').seconds.sum());print('rows',len(D),'gradient updates',12*960*4*12,'runtime',time.perf_counter()-start)
