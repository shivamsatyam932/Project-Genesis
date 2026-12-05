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
rates=np.array([.03,.15,.6,2.4]); policies=['context','shuffled','discounted','stationary','fixed0','fixed1','fixed2','fixed3']; rows=[]; costs=dict.fromkeys(policies,0.)
for seed in range(12):
 r=np.random.default_rng(3800+seed); a,b=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=3800+seed); m,e=train_test_split(b,test_size=.5,stratify=y[b],random_state=3800+seed)
 net=LogisticRegression(max_iter=300).fit(X[a],y[a]); W=np.c_[net.coef_,net.intercept_]
 def task(pool,k,regime):
  c=r.choice(10,2,False); ix=np.stack([r.choice(pool[y[pool]==j],k+16,False) for j in c]); z=X[ix].copy()
  if regime==1:z=1-z
  if regime==2:z=np.roll(z.reshape(2,k+16,8,8),2,axis=-1).reshape(z.shape)
  if regime==3:z=np.clip(z+r.normal(0,.25,z.shape),0,1)
  z=np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1);return z[:,:k].reshape(-1,65),np.repeat([0,1],k),z[:,k:].reshape(-1,65),np.repeat([0,1],16),W[c[1]]-W[c[0]]
 def feat(task):
  h,l,q,v,w=task; z=h@w; err=expit(z)-l; g=h.T@err/len(l); g1=h[::2].T@err[::2];g2=h[1::2].T@err[1::2];return np.array([1,np.log1p(np.mean(np.logaddexp(0,z)-l*z)),np.log1p(np.linalg.norm(g)),np.dot(g1,g2)/(np.linalg.norm(g1)*np.linalg.norm(g2)+1e-9),h[:,:64].mean()])
 def run(task,arm):
  h,l,q,v,w=task;w=w.copy()
  for _ in range(12):w-=rates[arm]*(h.T@(expit(h@w)-l)/len(l)+.01*w)
  z=q@w;return np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z)
 for k in [2,8]:
  A={p:np.tile(np.eye(5),(4,1,1)) for p in policies}; B={p:np.zeros((4,5)) for p in policies}; N={p:np.zeros(4) for p in policies}; S={p:np.zeros(4) for p in policies}; rng=np.random.default_rng(8000+seed*10+k)
  for j in range(180):
   regime=[0,1,2,0,2,1][j//30]; f=task(m,k,regime); audit=task(e,k,regime); transfer=task(e,k,3); coin=rng.random(); randomarm=rng.integers(4); fake=rng.normal(size=5);fake[0]=1
   for p in policies:
    ts=time.perf_counter()
    def choose(task):
     if p.startswith('fixed'):return int(p[-1])
     if p in ['context','shuffled']:
      x=feat(task) if p=='context' else fake; inv=np.linalg.inv(A[p]); score=np.einsum('i,aij,aj->a',x,inv,B[p])+.25*np.sqrt(np.einsum('i,aij,j->a',x,inv,x));return int(np.argmax(score))
     return int(np.argmax(np.where(N[p]>0,S[p]/np.maximum(N[p],1e-9)+.12*np.sqrt(np.log(N[p].sum()+2)/np.maximum(N[p],1e-9)),np.inf)))
    arm= randomarm if coin<.15 and not p.startswith('fixed') else choose(f); _,loss=run(f,arm)
    # audit uses controller before observing current feedback
    aa=choose(audit);ta=choose(transfer); acc,al=run(audit,aa); tac,tl=run(transfer,ta)
    if p in ['context','shuffled']:
     x=feat(f) if p=='context' else fake; A[p][arm]+=np.outer(x,x);B[p][arm]-=x*loss
    if p=='discounted':N[p]*=.92;S[p]*=.92
    N[p][arm]+=1;S[p][arm]-=loss;costs[p]+=time.perf_counter()-ts
    rows.append((seed,k*2,j,regime,p,acc,al,tac,tl))
D=pd.DataFrame(rows,columns=['seed','examples','round','regime','policy','acc','loss','transfer_acc','transfer_loss']);D.to_csv(Path(__file__).with_name('genesis_038_raw.csv'),index=False)
print(D.groupby('policy')[['acc','loss','transfer_acc','transfer_loss']].mean());print(D.groupby(['policy','examples']).acc.mean().unstack());print(D.groupby(['policy','regime']).loss.mean().unstack());P=D.groupby(['seed','policy']).loss.mean().unstack()
for p in ['shuffled','discounted','stationary','fixed2','fixed3']:
 d=P.context-P[p];print('context minus',p,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12))
print('costs',costs,'rows',len(D),'updates per policy',len(D)//len(policies)*36,'runtime',time.perf_counter()-start)
