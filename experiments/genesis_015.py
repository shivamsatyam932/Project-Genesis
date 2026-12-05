import numpy as np
from time import perf_counter
from sklearn.tree import DecisionTreeRegressor
from genesis_004 import configs
from genesis_011 import test
P=(4,8,16,32); A=(3,8,15); schedules=[(p,k) for p in P for k in A]+[(60,k) for k in range(9,13)]
def run(task,policy,first=12):
 a,x,Q,b=task; z=x.copy(); m=np.zeros_like(z); v=m.copy(); age=0;k=first; switched=False; features={}
 def fg(z):
  u=Q@z;return np.sum(a*u*u/2+b*u**4/4),Q.T@(a*u+b*u**3)
 initial,g=fg(z);prev=initial
 for t in range(1,61):
  method,lr=configs[k];age+=1
  if method=='sgd':step=g
  elif method=='momentum':m=.9*m+g;step=m
  elif method=='adam':
   m=.9*m+.1*g;v=.999*v+.001*g*g;step=m/(1-.9**age)/(np.sqrt(v/(1-.999**age))+1e-8)
  else:v=.9*v+.1*g*g;step=g/(np.sqrt(v)+1e-8)
  z=np.clip(z-lr*step,-1e6,1e6);loss,g=fg(z)
  if loss<.01*initial:return t,features
  if t in P and not switched:
   f=[np.log(max(loss/initial,1e-30)),np.log(max(loss/prev,1e-30)),np.log(max(np.linalg.norm(g)/max(np.linalg.norm(z),1e-12),1e-30))];features[t]=f
   new=policy(t,f)
   if new is not None:k=new;m.fill(0);v.fill(0);age=0;switched=True
  prev=loss
 return 61,features
def cost(h):return 10*(h>60)+h/61

def main():
 start=perf_counter();rows=[]
 for s in range(6):
  for n in (30,120):
   st=perf_counter();train=test(75000+s,n,0);H=[];F=[]
   for task in train:
    h,f=run(task,lambda t,x:None);F.append(f)
    H.append([run(task,lambda t,x,p=p,k=k:k if t==p else None,first=k if p==60 else 12)[0] for p,k in schedules])
   H=np.array(H);J=cost(H); fixed=schedules[J.mean(0).argmin()];adam=schedules[12+J[:,12:].mean(0).argmin()][1]; models={}
   for i,p in enumerate(P):
    idx=[j for j,f in enumerate(F) if p in f]; future=list(range(3*(i+1),12))+[15]; targets=np.column_stack([J[idx,3*i:3*i+3],J[np.ix_(idx,future)].min(1)])
    models[p]=DecisionTreeRegressor(max_depth=3,min_samples_leaf=5,random_state=s).fit([F[j][p] for j in idx],targets)
   print('train',s,n,round(perf_counter()-st,4),fixed,adam,flush=True)
   def learned(t,x):
    pred=models[t].predict([x])[0];i=pred.argmin();return A[i] if i<3 else None
   for f in range(3):
    data=test(85000+10*s+f,40,f)
    methods={'Adam':(adam,lambda t,x:None),'Fixed':(fixed[1] if fixed[0]==60 else 12,lambda t,x:fixed[1] if t==fixed[0] else None),'Heuristic':(12,lambda t,x:15 if x[1]>-.12 or t==32 else None),'Learned':(12,learned)}
    for name in np.random.default_rng(s+f).permutation(list(methods)):
     k,policy=methods[name];st=perf_counter();h=np.array([run(task,policy,k)[0] for task in data]);rows.append((s,n,f,name,(h<=60).mean(),h.mean(),(perf_counter()-st)*1000/len(h),cost(h).mean()))
 for n in (30,120):
  for f in range(3):
   for name in ('Adam','Fixed','Heuristic','Learned'):
    print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],0),5))
  for name in ('Adam','Fixed','Heuristic'):
   d=np.array([np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]=='Learned'])-np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]==name]) for s in range(6)]);print('paired',n,name,d.mean(),d.std(ddof=1)/np.sqrt(6))
 print('runtime',perf_counter()-start)
if __name__=='__main__':main()