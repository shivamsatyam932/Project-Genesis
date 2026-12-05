import numpy as np
from time import perf_counter
from sklearn.tree import DecisionTreeClassifier
from genesis_004 import configs
from genesis_011 import test
B=60; P=8; K=[3,8,12,15]
def evaluate(task, first, choose):
 a,x,Q,b=task; z=x.copy(); m=np.zeros_like(z); v=m.copy(); age=0; k=first
 def fg(z):
  u=Q@z; return np.sum(a*u*u/2+b*u**4/4),Q.T@(a*u+b*u**3)
 initial,g=fg(z); feat=None; prev=initial
 for t in range(1,B+1):
  method,lr=configs[k]; age+=1
  if method=='sgd': step=g
  elif method=='momentum': m=.9*m+g; step=m
  elif method=='adam':
   m=.9*m+.1*g; v=.999*v+.001*g*g; step=m/(1-.9**age)/(np.sqrt(v/(1-.999**age))+1e-8)
  else: v=.9*v+.1*g*g; step=g/(np.sqrt(v)+1e-8)
  z=np.clip(z-lr*step,-1e6,1e6); loss,g=fg(z)
  if loss<.01*initial:return t,feat
  if t==P:
   feat=[np.log(max(loss/initial,1e-30)),np.log(max(loss/prev,1e-30)),np.log(max(np.linalg.norm(g)/max(np.linalg.norm(z),1e-12),1e-30))]
   new=choose(feat)
   if new!=k: k=new; m.fill(0); v.fill(0); age=0
  prev=loss
 return 61,feat

def main():
 start=perf_counter(); rows=[]; overhead=[]
 for s in range(6):
  train=test(24000+s,120,0); t=perf_counter(); X=[]; H=[]
  for task in train:
   results=[evaluate(task,12,lambda x,k=k:k) for k in K]
   if results[0][1] is not None: X.append(results[0][1]); H.append([r[0] for r in results])
  X=np.array(X); H=np.array(H); labeltime=perf_counter()-t
  for n in (30,120):
   # use first n original tasks; all early successes have identical labels, so omit them
   # Adam at lr .3 is fixed in advance; train subset is indexed by eligible tasks
   xx=X[:n]; hh=H[:n]; J=10*(hh>60)+hh/61; fixed=K[J.mean(0).argmin()]; t=perf_counter(); model=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,random_state=s).fit(xx,np.array(K)[J.argmin(1)]); fit=perf_counter()-t
   overhead.append((s,n,len(xx),labeltime,fit))
   rng=np.random.default_rng(400+s)
   for f in range(3):
    data=test(34000+10*s+f,50,f)
    for name in rng.permutation(['Adam','FixedSwitch','Learned','RMS']):
     first=15 if name=='RMS' else 12
     choose={'Adam':lambda x:12,'FixedSwitch':lambda x:fixed,'Learned':lambda x:int(model.predict([x])[0]),'RMS':lambda x:15}[name]
     t=perf_counter(); h=np.array([evaluate(task,first,choose)[0] for task in data]); elapsed=perf_counter()-t
     rows.append((s,n,f,name,(h<=60).mean(),h.mean(),elapsed/len(h)*1000,(10*(h>60)+h/61).mean()))
 for n in (30,120):
  print('training',n,np.mean([r[2:] for r in overhead if r[1]==n],0))
  for f in range(3):
   for name in ['Adam','FixedSwitch','Learned','RMS']:
    print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],0),5))
  for other in ['Adam','FixedSwitch']:
   d=np.array([np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]=='Learned'])-np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]==other]) for s in range(6)]); print('paired cost',n,other,d.mean(),d.std(ddof=1)/np.sqrt(6))
 print('runtime',perf_counter()-start)
if __name__=='__main__':main()