import numpy as np
from sklearn.tree import DecisionTreeClassifier
from time import perf_counter
from genesis_004 import tasks, configs

def main():
 start=perf_counter(); rows=[]
 for s in range(8):
  X,L,H=tasks(200+s,240,0); Xv,Lv,Hv=tasks(400+s,120,0)
  # fixed objective: penalize failure, then capped time and final error
  def cost(L,H): return 10*(H>60)+H/61+.02*np.clip(np.log10(np.maximum(L,1e-15)),-15,15)
  C=cost(L,H); V=cost(Lv,Hv); fixed=C.mean(0).argmin(); adam=9+C[:,9:13].mean(0).argmin()
  rng=np.random.default_rng(s); candidates=[(d,n,w) for d in [1,2,3,5,8] for n in [3,10,25] for w in [0,1]]
  # two searches get identical 12 candidate fits; evolutionary search mutates incumbent
  def fit(p):
   d,n,w=p; y=(C if w else np.log10(np.maximum(L,1e-15))).argmin(1)
   m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=n,random_state=s).fit(X,y)
   return V[np.arange(len(Xv)),m.predict(Xv)].mean(),m
  initial=(3,10,0); base=fit(initial)[1]
  def search(evolve):
   p=initial; best,m=fit(p); seen={p}; history=[best]
   for i in range(11):
    pool=[q for q in candidates if q not in seen]; near=[q for q in pool if sum(a!=b for a,b in zip(p,q))==1]; pool=near if evolve and near else pool
    q=pool[rng.integers(len(pool))]; seen.add(q); v,model=fit(q)
    if v<best: best,m,p=v,model,q
    history.append(best)
   return m,history
  evo,eh=search(True); rand,rh=search(False)
  for f in range(3):
   xx,ll,hh=tasks(2000+10*s+f,120,f); ix=np.arange(len(xx)); cc=cost(ll,hh)
   for k,ch in enumerate([np.full(len(xx),fixed),np.full(len(xx),adam),base.predict(xx),evo.predict(xx),rand.predict(xx)]):
    h=hh[ix,ch]; rows.append([s,f,k,(h<=60).mean(),h.mean(),cc[ix,ch].mean()])
  print('seed',s,'validation',round(eh[0],3),round(eh[-1],3),round(rh[-1],3),flush=True)
 a=np.array(rows)
 for f in range(3):
  print('family',f)
  for k in range(5): print(k,np.round(a[(a[:,1]==f)&(a[:,2]==k),3:].mean(0),4))
  d=a[(a[:,1]==f)&(a[:,2]==3),5]-a[(a[:,1]==f)&(a[:,2]==4),5]; print('evo-random cost diff mean,SE',d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('seconds',perf_counter()-start)
if __name__=='__main__':main()