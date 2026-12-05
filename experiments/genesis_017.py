import numpy as np
from time import perf_counter
from genesis_016 import solve
from genesis_011 import test
from genesis_015 import cost

def shifted(seed,n,d,cond,rot,quartic):
 r=np.random.default_rng(seed); out=[]
 for _ in range(n):
  a=np.exp(r.uniform(-2,2))*np.exp(-r.uniform(*cond)*np.linspace(1,0,d)); x=r.normal(size=d); Q=np.linalg.qr(r.normal(size=(d,d)))[0] if rot else np.eye(d); b=np.array([r.uniform(0,.1) if quartic else 0.]);out.append((a,x,Q,b))
 return out

def main():
 start=perf_counter(); rows=[]; training=[]
 groups={'Adam':[(99,12,None,k) for k in range(9,13)],'Fixed':[(p,k,None,12) for p in (4,8,16,32) for k in (3,8,15)],'Learned':[(4,15,(t,q),12) for t in (12,20,32) for q in (.01,.02,.05,.1)]}
 for s in range(8):
  data=test(260000+s,80,0); tables={}
  for name,g in groups.items():
   st=perf_counter(); tables[name]=np.array([[solve(task,*c)[0] for c in g] for task in data]);training.append((name,perf_counter()-st))
  suites={'original':test(270000+s,30,2),'wide':shifted(280000+s,30,80,(0,5),True,False),'ill':shifted(290000+s,30,20,(7,12),True,False),'mixed':shifted(300000+s,30,80,(7,12),True,True)}
  for n in (20,80):
   chosen={name:g[np.argmin(cost(tables[name][:n]).mean(0))] for name,g in groups.items()};chosen['Manual']=(4,15,(20,.01),12)
   print('chosen',s,n,chosen)
   for f,tasks in suites.items():
    for name in np.random.default_rng(s+n).permutation(list(chosen)):
     st=perf_counter(); h=np.array([solve(task,*chosen[name])[0] for task in tasks]);ms=(perf_counter()-st)*1000/len(tasks);rows.append((s,n,f,name,(h<=60).mean(),h.mean(),ms,cost(h).mean()))
 for n in (20,80):
  for f in suites:
   for name in ('Adam','Fixed','Learned','Manual'):
    print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],axis=0),5))
   for name in ('Adam','Manual'):
    d=np.array([next(r[7] for r in rows if r[:4]==(s,n,f,'Learned'))-next(r[7] for r in rows if r[:4]==(s,n,f,name)) for s in range(8)]);print('paired',n,f,name,d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('training',[(k,np.mean([v for name,v in training if name==k])) for k in groups]);print('runtime',perf_counter()-start)
if __name__=='__main__':main()