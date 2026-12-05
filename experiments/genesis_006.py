import numpy as np
from sklearn.tree import DecisionTreeClassifier
from genesis_004 import tasks
from time import perf_counter

def cost(L,H): return 10*(H>60)+H/61+.02*np.clip(np.log10(np.maximum(L,1e-15)),-15,15)
def main():
 start=perf_counter(); rows=[]; histories=[]
 for s in range(10):
  X,L,H=tasks(6000+s,180,0); Vx,Vl,Vh=tasks(7000+s,100,0); C=cost(L,H); V=cost(Vl,Vh)
  tests=[tasks(8000+10*s+f,100,f) for f in range(3)]
  for n in [60,180]:
   grid=[(d,l,w) for d in [1,2,3,5,8] for l in [3,10,25] for w in [0,1]]; initial=(3,10,0)
   def fit(p):
    d,l,w=p; y=(C if w else np.log10(np.maximum(L,1e-15))).argmin(1); m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=l,random_state=s).fit(X[:n],y[:n]); return V[np.arange(len(V)),m.predict(Vx)].mean(),m
   models=[]
   for mode in ['random','uniform','adaptive']:
    rng=np.random.default_rng(100*s+n); p=initial; best,m=fit(p); seen={p}; counts=np.zeros(3); reward=np.zeros(3); hist=[best]
    for t in range(11):
     pool=[q for q in grid if q not in seen]; groups=[[q for q in pool if q[j]!=p[j] and sum(a!=b for a,b in zip(p,q))==1] for j in range(3)]; avail=[j for j in range(3) if groups[j]]; j=None
     if mode!='random' and avail:
      if mode=='uniform': j=rng.choice(avail)
      else: j=max(avail,key=lambda k: reward[k]/max(1,counts[k])+.15*np.sqrt(np.log(t+2)/(counts[k]+1)))
      pool=groups[j]
     q=pool[rng.integers(len(pool))]; seen.add(q); v,mm=fit(q)
     if j is not None: counts[j]+=1; reward[j]+=max(0,best-v)
     if v<best: best,m,p=v,mm,q
     hist.append(best)
    models.append(m); histories.append([s,n,mode,hist[0],hist[-1]])
   fixed=C[:n].mean(0).argmin(); adam=9+C[:n,9:13].mean(0).argmin()
   for f,(xx,ll,hh) in enumerate(tests):
    cc=cost(ll,hh); ix=np.arange(len(xx)); choices=[np.full(len(xx),fixed),np.full(len(xx),adam)]+[m.predict(xx) for m in models]
    for k,ch in enumerate(choices): rows.append([s,n,f,k,(hh[ix,ch]<=60).mean(),hh[ix,ch].mean(),cc[ix,ch].mean()])
  print('seed',s,flush=True)
 a=np.array(rows)
 for n in [60,180]:
  for f in range(3):
   b=a[(a[:,1]==n)&(a[:,2]==f)]; print(n,f, np.round(np.array([b[b[:,3]==k,4:].mean(0) for k in range(5)]),4)); d=b[b[:,3]==4,6]-b[b[:,3]==3,6]; print('adaptive-uniform cost diff, SE',d.mean(),d.std(ddof=1)/np.sqrt(len(d)))
 for n in [60,180]:
  for mode in ['random','uniform','adaptive']: print('validation',n,mode,np.mean([[h[3],h[4]] for h in histories if h[1]==n and h[2]==mode],axis=0))
 print('seconds',perf_counter()-start)
if __name__=='__main__':main()