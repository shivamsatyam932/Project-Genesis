import numpy as np
from sklearn.tree import DecisionTreeClassifier
from genesis_004 import tasks
from genesis_006 import cost
from time import perf_counter
from itertools import product

def main():
 start=perf_counter(); rows=[]; grid=list(product([1,2,3,5,8],[3,10,25],[0,1])); initial=(3,10,0)
 for s in range(5):
  counts=np.zeros(3); rewards=np.zeros(3)
  for ep in range(6):
   family=0 if ep<4 else ep-3
   X,L,H=tasks(100000+s*100+ep,24,family); Vx,Vl,Vh=tasks(200000+s*100+ep,20,family); Tx,Tl,Th=tasks(300000+s*100+ep,24,family)
   C=cost(L,H); V=cost(Vl,Vh); T=cost(Tl,Th); labels=[np.log10(np.maximum(L,1e-15)).argmin(1),C.argmin(1)]
   for mode in ['uniform','reset','persistent']:
    rng=np.random.default_rng(400000+s*100+ep); c=counts.copy() if mode=='persistent' else np.zeros(3); r=rewards.copy() if mode=='persistent' else np.zeros(3)
    def fit(p):
     d,l,w=p; m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=l,random_state=s).fit(X,labels[w]); return V[np.arange(len(V)),m.predict(Vx)].mean(),m
    p=initial; best,m=fit(p); seen={p}
    for t in range(11):
     pool=[q for q in grid if q not in seen]; groups=[[q for q in pool if q[j]!=p[j] and sum(a!=b for a,b in zip(p,q))==1] for j in range(3)]; avail=[j for j in range(3) if groups[j]]; j=None
     if avail:
      j=rng.choice(avail) if mode=='uniform' else max(avail,key=lambda k:r[k]/max(1,c[k])+.15*np.sqrt(np.log(c.sum()+2)/(c[k]+1)))
      pool=groups[j]
     q=pool[rng.integers(len(pool))]; seen.add(q); v,mm=fit(q)
     if j is not None: c[j]+=1; r[j]+=max(0,best-v)
     if v<best: best,m,p=v,mm,q
    if mode=='persistent': counts,rewards=c,r
    ch=m.predict(Tx); ix=np.arange(len(Tx)); rows.append([s,ep,mode,best,T[ix,ch].mean(),(Th[ix,ch]<=60).mean(),Th[ix,ch].mean()])
   adam=9+C[:,9:13].mean(0).argmin(); rows.append([s,ep,'adam',0,T[:,adam].mean(),(Th[:,adam]<=60).mean(),Th[:,adam].mean()])
  print('seed',s,flush=True)
 for ep in range(6):
  print('episode',ep)
  for mode in ['uniform','reset','persistent','adam']:
   a=np.array([x[3:] for x in rows if x[1]==ep and x[2]==mode]); print(mode,np.round(a.mean(0),4))
 for mode in ['uniform','reset']:
  d=np.array([np.mean([x[4] for x in rows if x[0]==s and x[1]>=4 and x[2]=='persistent'])-np.mean([x[4] for x in rows if x[0]==s and x[1]>=4 and x[2]==mode]) for s in range(5)]); print('transfer paired cost persistent minus',mode,d.mean(),d.std(ddof=1)/np.sqrt(5))
 print('seconds',perf_counter()-start)
if __name__=='__main__':main()