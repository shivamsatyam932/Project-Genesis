import numpy as np
from sklearn.tree import DecisionTreeClassifier
from genesis_004 import tasks
from genesis_006 import cost
from itertools import product
from time import perf_counter

def main():
 start=perf_counter(); rows=[]; grid=list(product([1,2,3,5,8],[3,10,25],[0,1])); initial=(3,10,0)
 for s in range(8):
  mem={mode:np.zeros((2,3)) for mode in ['global','context']}; choices={mode:[] for mode in ['uniform','reset','global','context']}
  context_mem=np.zeros((2,2,3))
  for ep in range(8):
   family=0 if ep<6 else ep-5; n=24 if ep%2==0 else 72
   X,L,H=tasks(510000+s*100+ep,n,family); Vx,Vl,Vh=tasks(520000+s*100+ep,24,family); Tx,Tl,Th=tasks(530000+s*100+ep,32,family)
   C=cost(L,H); V=cost(Vl,Vh); T=cost(Tl,Th); labels=[np.log10(np.maximum(L,1e-15)).argmin(1),C.argmin(1)]
   for mode in choices:
    rng=np.random.default_rng(540000+s*100+ep); local=np.zeros((2,3)); ctx=int(n>24)
    def fit(p):
     d,l,w=p; m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=l,random_state=s).fit(X,labels[w]); return V[np.arange(len(V)),m.predict(Vx)].mean(),m
    p=initial; best,m=fit(p); seen={p}
    for t in range(11):
     pool=[q for q in grid if q not in seen]; groups=[[q for q in pool if q[j]!=p[j] and sum(a!=b for a,b in zip(p,q))==1] for j in range(3)]; avail=[j for j in range(3) if groups[j]]; j=None
     if avail:
      if mode=='uniform': j=rng.choice(avail)
      else:
       prior=mem[mode] if mode in mem else np.zeros((2,3)); stats=local+prior
       # Context memory is stored separately by sample-size regime below.
       if mode=='context': stats=local+context_mem[ctx]
       score=stats[1]/np.maximum(1,stats[0])+.15*np.sqrt(np.log(stats[0].sum()+2)/(stats[0]+1)); j=max(avail,key=lambda k:score[k])
      pool=groups[j]
     q=pool[rng.integers(len(pool))]; seen.add(q); v,mm=fit(q)
     if j is not None: local[0,j]+=1; local[1,j]+=max(0,best-v)
     if v<best: best,m,p=v,mm,q
    if mode=='global': mem[mode]+=local
    if mode=='context': context_mem[ctx]+=local
    choices[mode].append(p); ch=m.predict(Tx); ix=np.arange(len(Tx)); rows.append([s,ep,mode,T[ix,ch].mean(),(Th[ix,ch]<=60).mean(),Th[ix,ch].mean()])
   adam=9+C[:,9:13].mean(0).argmin(); rows.append([s,ep,'adam',T[:,adam].mean(),(Th[:,adam]<=60).mean(),Th[:,adam].mean()])
  print('seed',s, 'context vs global different configs',sum(a!=b for a,b in zip(choices['context'],choices['global'])),flush=True)
 for ep in range(8):
  print('episode',ep)
  for mode in ['uniform','reset','global','context','adam']:
   a=np.array([x[3:] for x in rows if x[1]==ep and x[2]==mode]); print(mode,np.round(a.mean(0),4))
 for mode in ['uniform','reset','global','adam']:
  d=np.array([np.mean([x[3] for x in rows if x[0]==s and x[1]>=6 and x[2]=='context'])-np.mean([x[3] for x in rows if x[0]==s and x[1]>=6 and x[2]==mode]) for s in range(8)]); print('transfer paired cost context minus',mode,d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('seconds',perf_counter()-start)
if __name__=='__main__':main()