import numpy as np
from time import perf_counter
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from genesis_004 import tasks
from genesis_011 import run,test,feature

def main():
 start=perf_counter(); rows=[]; overhead=[]
 for s in range(8):
  for n in (40,160):
   t=perf_counter(); X,_,H=tasks(72000+s,n,0); J=10*(H>60)+H/61; labels=perf_counter()-t
   base=9+J[:,9:13].mean(0).argmin(); fixed=J.mean(0).argmin()
   t=perf_counter(); forest=RandomForestRegressor(n_estimators=24,max_depth=3,min_samples_leaf=5,random_state=s,n_jobs=1).fit(X,J); fit=perf_counter()-t
   def teacher(x):
    p=np.array([tr.predict(x.astype(np.float32)) for tr in forest.estimators_]); k=p.mean(0).argmin(1); d=p[:,:,base]-p[:,np.arange(len(x)),k]; return np.where(d.mean(0)-d.std(0)>.25,k,base)
   t=perf_counter(); rng=np.random.default_rng(82000+s); # unlabeled feature interpolation, no test access
   i,j=rng.integers(n,size=(2,2048)); w=rng.random((2048,1)); U=w*X[i]+(1-w)*X[j]; y=teacher(U); student=DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=s).fit(U,y); dist=perf_counter()-t
   t=perf_counter(); direct=DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=s).fit(X,J.argmin(1)); directfit=perf_counter()-t
   overhead.append((n,labels,fit,dist,directfit))
   for f in range(3):
    data=test(92000+10*s+f,60,f)
    for name in rng.permutation(['Adam','Fixed','Teacher','Student','Direct']):
     t=perf_counter(); hits=[]; switches=0
     for a,x,Q,b in data:
      if name=='Adam': k=base
      elif name=='Fixed': k=fixed
      else:
       xx=np.array([feature(a,x,Q,b)])
       k=int((teacher(xx) if name=='Teacher' else (student if name=='Student' else direct).predict(xx))[0])
      switches+=k!=base; hits.append(run(a,x,Q,b,k))
     elapsed=perf_counter()-t; h=np.array(hits); rows.append((s,n,f,name,(h<=60).mean(),h.mean(),elapsed/len(h)*1000,switches/len(h)))
 for n in (40,160):
  print('overhead seconds',n,np.mean([r[1:] for r in overhead if r[0]==n],0))
  for f in range(3):
   for name in ['Adam','Fixed','Teacher','Student','Direct']:
    print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],0),5))
  for metric in (4,6):
   d=[np.mean([r[metric] for r in rows if r[0]==s and r[1]==n and r[3]=='Student'])-np.mean([r[metric] for r in rows if r[0]==s and r[1]==n and r[3]=='Adam']) for s in range(8)]; print('paired student minus Adam',n,metric,np.mean(d),np.std(d,ddof=1)/np.sqrt(8))
 print('runtime',perf_counter()-start)
if __name__=='__main__':main()