import numpy as np
from sklearn.ensemble import RandomForestRegressor
from genesis_004 import tasks
from time import perf_counter

def main():
 start=perf_counter(); rows=[]
 for s in range(8):
  X,_,H=tasks(31000+s,160,0); J=10*(H>60)+H/61
  tests=[tasks(41000+10*s+f,80,f) for f in range(3)]
  for n in (40,160):
   base=9+J[:n,9:13].mean(0).argmin(); fixed=J[:n].mean(0).argmin()
   model=RandomForestRegressor(n_estimators=24,max_depth=3,min_samples_leaf=5,random_state=s,n_jobs=1).fit(X[:n],J[:n])
   for f,(xx,_,hh) in enumerate(tests):
    p=np.array([t.predict(xx) for t in model.estimators_]); mean=p.mean(0); sel=mean.argmin(1); idx=np.arange(len(xx)); delta=p[:,:,base]-p[:,idx,sel]; mu=delta.mean(0); sd=delta.std(0)
    for name,c in [('Adam',np.full(len(xx),base)),('Fixed',np.full(len(xx),fixed)),('MeanGate',np.where(mu>.25,sel,base)),('Uncertainty',np.where(mu-sd>.25,sel,base))]:
     h=hh[idx,c]; rows.append((s,n,f,name,np.mean(h<=60),h.mean(),np.mean(10*(h>60)+h/61),np.mean(c!=base)))
 for n in (40,160):
  for f in range(3):
   print(n,f)
   for name in ('Adam','Fixed','MeanGate','Uncertainty'):
    a=np.array([r[4:] for r in rows if r[1:4]==(n,f,name)]); print(name,np.round(a.mean(0),4))
   a=np.array([r[6] for r in rows if r[1:4]==(n,f,'Uncertainty')]); b=np.array([r[6] for r in rows if r[1:4]==(n,f,'MeanGate')]); d=a-b; print('paired uncertainty-mean',d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('seconds',perf_counter()-start)
if __name__=='__main__': main()