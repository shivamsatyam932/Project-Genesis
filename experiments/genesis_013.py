import numpy as np
from time import perf_counter
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from genesis_004 import tasks
from genesis_011 import run,test,feature

def compile_tree(model):
 t=model.tree_; lines=['def predict(x):']
 def emit(i,depth):
  pad=' '*depth
  if t.children_left[i]==-1: lines.append(pad+'return '+str(int(model.classes_[t.value[i].argmax()])))
  else:
   lines.append(pad+f'if x[{t.feature[i]}] <= {float(t.threshold[i])!r}:'); emit(t.children_left[i],depth+1); lines.append(pad+'else:'); emit(t.children_right[i],depth+1)
 emit(0,1); scope={}; exec('\n'.join(lines),{},scope); return scope['predict']

def main():
 start=perf_counter(); rows=[]; overhead=[]
 for s in range(6):
  for n in (40,160):
   t=perf_counter(); X,_,H=tasks(130000+s,n,0); J=10*(H>60)+H/61; label=perf_counter()-t; base=9+J[:,9:13].mean(0).argmin(); fixed=J.mean(0).argmin()
   t=perf_counter(); forest=RandomForestRegressor(n_estimators=24,max_depth=3,min_samples_leaf=5,random_state=s,n_jobs=1).fit(X,J)
   rng=np.random.default_rng(140000+s); i,j=rng.integers(n,size=(2,2048)); w=rng.random((2048,1)); U=w*X[i]+(1-w)*X[j]; p=np.array([tr.predict(U.astype(np.float32)) for tr in forest.estimators_]); k=p.mean(0).argmin(1); d=p[:,:,base]-p[:,np.arange(len(U)),k]; y=np.where(d.mean(0)-d.std(0)>.25,k,base); student=DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=s).fit(U,y); train=perf_counter()-t
   t=perf_counter(); compiled=compile_tree(student); ct=perf_counter()-t; overhead.append((n,label,train,ct))
   for f in range(3):
    data=test(150000+10*s+f,50,f); xx=np.array([feature(*z) for z in data],dtype=np.float32); assert np.array_equal(student.predict(xx),[compiled(z) for z in xx]);
    for name in rng.permutation(['Adam','Fixed','Student','Compiled']):
     t=perf_counter(); hits=[]; switches=0
     for a,x,Q,b in data:
      if name=='Adam': k=base
      elif name=='Fixed': k=fixed
      else:
       z=np.asarray(feature(a,x,Q,b),dtype=np.float32); k=compiled(z) if name=='Compiled' else int(student.predict(z[None,:])[0])
      hits.append(run(a,x,Q,b,k)); switches+=k!=base
     h=np.array(hits); rows.append((s,n,f,name,(h<=60).mean(),h.mean(),(perf_counter()-t)/len(h)*1000,switches/len(h)))
 for n in (40,160):
  print('overhead seconds',n,np.mean([r[1:] for r in overhead if r[0]==n],0))
  for f in range(3):
   for name in ['Adam','Fixed','Student','Compiled']: print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],0),5))
  for other in ['Adam','Student']:
   d=np.array([np.mean([r[6] for r in rows if r[:2]==(s,n) and r[3]=='Compiled'])-np.mean([r[6] for r in rows if r[:2]==(s,n) and r[3]==other]) for s in range(6)]); print('paired ms',n,other,d.mean(),d.std(ddof=1)/np.sqrt(6))
 print('runtime',perf_counter()-start)
if __name__=='__main__':main()