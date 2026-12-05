import numpy as np
from time import perf_counter
from genesis_004 import configs
from genesis_011 import test
from genesis_015 import run as oldrun, cost
# Fixed evaluator; rescue uses remaining budget, never restarts position.
def solve(task, p=4, k=15, rescue=None, first=12):
 a,x,Q,b=task; z=x.copy(); m=np.zeros_like(z); v=m.copy(); age=0; alg=first
 def fg(z):
  u=Q@z; return np.sum(a*u*u/2+b*u**4/4), Q.T@(a*u+b*u**3)
 initial,g=fg(z); loss=initial; rescued=False
 for t in range(1,61):
  method,lr=configs[alg]; age+=1
  if method=='sgd': step=g
  elif method=='momentum': m=.9*m+g;step=m
  elif method=='adam':
   m=.9*m+.1*g;v=.999*v+.001*g*g;step=m/(1-.9**age)/(np.sqrt(v/(1-.999**age))+1e-8)
  else: v=.9*v+.1*g*g;step=g/(np.sqrt(v)+1e-8)
  z=np.clip(z-lr*step,-1e6,1e6);loss,g=fg(z)
  if loss<.01*initial:return t,rescued
  new=None
  if t==p:new=k
  if rescue is not None and t==rescue[0] and loss/initial>rescue[1]:new=12;rescued=True
  if new is not None:alg=new;m.fill(0);v.fill(0);age=0
 return 61,rescued

def main():
 start=perf_counter(); rows=[]; trainrows=[]
 fixed=[(p,k,None,12) for p in (4,8,16,32) for k in (3,8,15)]
 adaptive=[(4,15,(t,q),12) for t in (12,20,32) for q in (.01,.02,.05,.1)]
 adam=[(99,12,None,k) for k in range(9,13)]
 for s in range(8):
  data=test(160000+s,80,0); st=perf_counter()
  groups=[adam,fixed,adaptive]; tables=[]
  for group in groups:tables.append(np.array([[solve(task,*c)[0] for c in group] for task in data]))
  trainrows.append(perf_counter()-st)
  for n in (20,80):
   chosen=[group[np.argmin(cost(h[:n]).mean(0))] for group,h in zip(groups,tables)]
   methods=dict(zip(('Adam','Fixed','Rescue'),chosen));methods['AlwaysRescue']=(4,15,(20,.01),12)
   print('chosen',s,n,chosen,flush=True)
   for f in range(3):
    tasks=test(170000+10*s+f,60,f)
    for name in np.random.default_rng(s*100+n+f).permutation(list(methods)):
     st=perf_counter(); out=[solve(task,*methods[name]) for task in tasks]; ms=(perf_counter()-st)*1000/len(tasks);h,r=np.array(out).T
     rows.append((s,n,f,name,(h<=60).mean(),h.mean(),ms,cost(h).mean(),r.mean()))
 for n in (20,80):
  for f in range(3):
   for name in ('Adam','Fixed','Rescue','AlwaysRescue'):
    print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],0),5))
  for name in ('Adam','Fixed','AlwaysRescue'):
   d=np.array([np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]=='Rescue'])-np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]==name]) for s in range(8)])
   print('paired',n,name,d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('training seconds per seed',np.mean(trainrows),'runtime',perf_counter()-start)
if __name__=='__main__':main()