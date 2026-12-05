import numpy as np
from time import perf_counter
from genesis_017 import shifted
from genesis_016 import solve
from genesis_011 import test
from genesis_015 import cost
# Initial gradient concentration, dimension-normalized; no privileged Hessian access.
def feature(task):
 a,x,Q,b=task; u=Q@x; g=Q.T@(a*u+b*u**3); return np.log(np.linalg.norm(g)*np.linalg.norm(x)/(abs(g@x)+1e-12))

def main():
 start=perf_counter(); rows=[]; overhead=[]
 for s in range(8):
  train=test(380000+s,80,0); suites={'original':test(390000+s,30,2),'wide':shifted(400000+s,30,80,(0,5),True,False),'ill':shifted(410000+s,30,20,(7,12),True,False),'mixed':shifted(420000+s,30,80,(7,12),True,True)}
  for n in (20,80):
   st=perf_counter(); data=train[:n]; ag=[(99,12,None,k) for k in range(9,13)]; rg=[(4,15,(t,q),12) for t in (12,20,32) for q in (.01,.02,.05,.1)]
   def tune(group):return group[np.argmin([np.mean(cost(np.array([solve(x,*c)[0] for x in data]))) for c in group])]
   adam=tune(ag); recovery=tune(rg); manual=(4,15,(20,.01),12); threshold=np.quantile([feature(x) for x in data],.95); overhead.append((n,perf_counter()-st)); print('threshold',s,n,threshold,flush=True)
   for f,tasks in suites.items():
    for name in np.random.default_rng(s+n).permutation(['Adam','Recovery','Manual','Gate','Rule']):
     st=perf_counter(); h=[]; switches=0
     for x in tasks:
      if name=='Adam': c=adam
      elif name=='Recovery':c=recovery
      elif name=='Manual':c=manual
      else:
       flag=feature(x)>(threshold if name=='Gate' else np.log(2)); switches+=flag; c=adam if flag else (recovery if name=='Gate' else manual)
      h.append(solve(x,*c)[0])
     ms=(perf_counter()-st)*1000/len(tasks); h=np.array(h); rows.append((s,n,f,name,(h<=60).mean(),h.mean(),ms,cost(h).mean(),switches/len(tasks)))
 for n in (20,80):
  for f in (*suites,'all'):
   for name in ['Adam','Recovery','Manual','Gate','Rule']:
    print(n,f,name,np.round(np.mean([r[4:] for r in rows if r[1]==n and (r[2]==f or f=='all') and r[3]==name],0),5))
  for name in ['Adam','Recovery','Manual','Rule']:
   d=np.array([np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]=='Gate'])-np.mean([r[7] for r in rows if r[:2]==(s,n) and r[3]==name]) for s in range(8)]);print('paired',n,name,d.mean(),d.std(ddof=1)/np.sqrt(8))
 print('training',[(n,np.mean([v for k,v in overhead if k==n])) for n in (20,80)]);print('runtime',perf_counter()-start)
if __name__=='__main__':main()