import numpy as np
from sklearn.tree import DecisionTreeRegressor
from genesis_004 import tasks,configs
from time import perf_counter

def main():
 start=perf_counter(); rows=[]
 for s in range(8):
  X,L,H=tasks(9000+s,160,0)
  J=10*(H>60)+H/61
  base=9+J[:,9:13].mean(0).argmin()
  for n in (40,160):
   fixed=J[:n].mean(0).argmin()
   model=DecisionTreeRegressor(max_depth=3,min_samples_leaf=10,random_state=s).fit(X[:n],J[:n])
   for f in range(3):
    xx,ll,hh=tasks(20000+10*s+f,80,f); jj=10*(hh>60)+hh/61; p=model.predict(xx); sel=p.argmin(1); idx=np.arange(len(xx)); gate=np.where(p[:,base]-p[idx,sel]>.25,sel,base)
    for name,c in [('Adam',np.full(80,base)),('Fixed',np.full(80,fixed)),('Learned',sel),('Gated',gate)]:
     h=hh[idx,c]; rows.append((s,n,f,name,np.mean(h<=60),h.mean(),jj[idx,c].mean(),np.mean(c!=base)))
 for n in (40,160):
  for f in range(3):
   print(n,f)
   for name in ('Adam','Fixed','Learned','Gated'):
    a=np.array([r[4:] for r in rows if r[1:4]==(n,f,name)]); print(name,np.round(a.mean(0),4))
   a=np.array([r[6] for r in rows if r[1:4]==(n,f,'Gated')]); b=np.array([r[6] for r in rows if r[1:4]==(n,f,'Adam')]); d=a-b; print('paired gate-adam',d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('seconds',perf_counter()-start)
if __name__=='__main__': main()