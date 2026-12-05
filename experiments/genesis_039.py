import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.stats import t
from pathlib import Path
start=time.perf_counter(); X,y=load_digits(return_X_y=True); X=X/16
rates=[.03,.15,.6,2.4]; policies=['residual','shuffled','ungated','fixed03','fixed15','fixed60','fixed240','rule']; rows=[]; costs=dict.fromkeys(policies,0.)
for seed in range(12):
 r=np.random.default_rng(3900+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=3900+seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=3900+seed)
 net=LogisticRegression(max_iter=300).fit(X[a],y[a]); W=np.c_[net.coef_,net.intercept_]
 def task(pool,k,regime):
  c=r.choice(10,2,False); ix=np.stack([r.choice(pool[y[pool]==j],k+16,False) for j in c]); z=X[ix].copy()
  if regime==1:z=1-z
  if regime==2:z=np.roll(z.reshape(2,k+16,8,8),2,axis=-1).reshape(z.shape)
  if regime==3:z=np.clip(z+r.normal(0,.35,z.shape),0,1)
  if regime==4:z=np.roll(z.reshape(2,k+16,8,8),2,axis=-2).reshape(z.shape)
  z=np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1);return z[:,:k].reshape(-1,65),np.repeat([0,1],k),z[:,k:].reshape(-1,65),np.repeat([0,1],16),W[c[1]]-W[c[0]]
 def feat(task):
  h,l,q,v,w=task; z=h@w; g=h.T@(expit(z)-l)/len(l); return np.array([1,np.log1p(np.mean(np.logaddexp(0,z)-l*z)),np.log1p(np.linalg.norm(g)),h[:,:64].mean()])
 def run(task,arm,steps):
  h,l,q,v,w=task;w=w.copy()
  for _ in range(steps):w-=rates[arm]*(h.T@(expit(h@w)-l)/len(l)+.01*w)
  z=q@w;return np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z)
 for k in [2,8]:
  A={p:np.tile(np.eye(4),(4,1,1)) for p in policies}; B={p:np.zeros((4,4)) for p in policies}; rng=np.random.default_rng(9000+seed*10+k); history=[]
  for j in range(180):
   regime=int(rng.integers(3)); f=task(m,k,regime); audit=task(e,k,regime); transfer=task(e,k,3+j%2); arm=int(rng.choice([0,1,3])); history.append(feat(f)); fake=history[int(rng.integers(len(history)))];
   for p in policies:
    ts=time.perf_counter(); adaptive=p in ['residual','shuffled','ungated'];
    def choose(task):
     if p.startswith('fixed'):return ['fixed03','fixed15','fixed60','fixed240'].index(p)
     x=feat(task) if p!='shuffled' else fake
     if p=='rule':return 0 if x[1]<.1 else 2 if x[1]>1 else 3
     inv=np.linalg.inv(A[p]); mean=np.einsum('i,aij,aj->a',x,inv,B[p]); sd=np.sqrt(np.einsum('i,aij,j->a',x,inv,x)); score=mean-(.15*sd if p!='ungated' else 0);score[2]=0;return int(np.argmax(score))
    aa=choose(audit);ta=choose(transfer); acc,al=run(audit,aa,12 if adaptive or p=='rule' else 13); tac,tl=run(transfer,ta,12 if adaptive or p=='rule' else 13)
    if adaptive:
     x=feat(f) if p!='shuffled' else fake; _,base=run(f,2,6);_,alt=run(f,arm,6);A[p][arm]+=np.outer(x,x);B[p][arm]+=x*(base-alt)
    else:run(f,choose(f),12 if p=='rule' else 13)
    costs[p]+=time.perf_counter()-ts;rows.append((seed,k*2,j,regime,p,acc,al,tac,tl,aa))
D=pd.DataFrame(rows,columns=['seed','examples','round','regime','policy','acc','loss','transfer_acc','transfer_loss','arm']);D.to_csv(Path(__file__).with_name('genesis_039_raw.csv'),index=False)
print(D.groupby('policy')[['acc','loss','transfer_acc','transfer_loss']].mean());print(D.groupby(['policy','examples']).acc.mean().unstack());print(D.groupby(['policy','regime']).loss.mean().unstack());print(D.groupby(['policy',D['round']//60]).loss.mean().unstack());P=D.groupby(['seed','policy']).loss.mean().unstack()
for p in ['shuffled','ungated','fixed60','rule']:
 d=P.residual-P[p];print('residual minus',p,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12))
print('costs',costs,'rows',len(D),'runtime',time.perf_counter()-start)
