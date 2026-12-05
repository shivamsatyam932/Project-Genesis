import numpy as np
from time import perf_counter
from genesis_004 import configs
from genesis_017 import shifted
from genesis_011 import test
from genesis_015 import cost
from genesis_018 import feature
# All methods share the same evaluator and 61 maximum loss-gradient calls.
def run(task, center, mode, threshold, adam):
 a,x,Q,b=task; z=x+center; m=np.zeros_like(z);v=m.copy();age=0;alg=adam; route=False
 def fg(z):
  u=Q@(z-center);return np.sum(a*u*u/2+b*u**4/4),Q.T@(a*u+b*u**3)
 initial,g=fg(z);g0=g.copy();z0=z.copy()
 if mode=='origin':route=np.log(np.linalg.norm(g)*np.linalg.norm(z)/(abs(g@z)+1e-12))>threshold
 score=0.
 for t in range(1,61):
  method,lr=configs[alg];age+=1
  if method=='adam':
   m=.9*m+.1*g;v=.999*v+.001*g*g;step=m/(1-.9**age)/(np.sqrt(v/(1-.999**age))+1e-8)
  else:v=.9*v+.1*g*g;step=g/(np.sqrt(v)+1e-8)
  z=z-lr*step;loss,g=fg(z)
  if t==4:
   dg=g-g0; dx=z-z0;score=np.log(np.linalg.norm(dg)*np.linalg.norm(dx)/(abs(dg@dx)+1e-12))
  if loss<.01*initial:return t,score,route
  new=None
  if t==4 and mode!='adam':
   if mode=='secant':route=score>threshold
   if not route:new=15
  if t==20 and mode!='adam' and not route:new=12
  if new is not None:alg=new;m.fill(0);v.fill(0);age=0
 return 61,score,route

def main():
 start=perf_counter();rows=[];traincost=[]
 for s in range(6):
  train=test(510000+s,80,0);zero=np.zeros(20)
  suites={'ordinary':shifted(520000+s,25,20,(0,5),True,False),'wide':shifted(530000+s,25,80,(0,5),True,False),'ill':shifted(540000+s,25,20,(7,12),True,False),'mixed':shifted(550000+s,25,80,(7,12),True,True)}
  for n in (20,80):
   st=perf_counter();data=train[:n];adam=min(range(9,13),key=lambda k:cost(np.array([run(x,zero,'adam',0,k)[0] for x in data])).mean());scores=[run(x,zero,'adam',0,adam)[1] for x in data];q=np.quantile(scores,.95);old=np.quantile([feature(x) for x in data],.95);traincost.append((n,perf_counter()-st));
   methods={'Adam':('adam',0),'Manual':('manual',0),'Origin':('origin',old),'Secant':('secant',q),'FixedSecant':('secant',np.log(2))}
   for f,tasks in suites.items():
    centers=[np.random.default_rng(600000+s*1000+i).normal(0,10,len(x[1])) for i,x in enumerate(tasks)]
    for shift in (0,1):
     for name in np.random.default_rng(s+n+shift).permutation(list(methods)):
      st=perf_counter();out=[run(x,c*shift,*methods[name],adam) for x,c in zip(tasks,centers)];ms=(perf_counter()-st)*1000/len(tasks);h,_,r=np.array(out).T;rows.append((s,n,f,shift,name,(h<=60).mean(),h.mean(),ms,cost(h).mean(),r.mean()))
 for n in (20,80):
  for shift in (0,1):
   for f in (*suites,'all'):
    for name in methods:
     a=np.array([r[5:] for r in rows if r[1]==n and r[3]==shift and r[4]==name and (f=='all' or r[2]==f)]);print(n,shift,f,name,np.round(a.mean(0),5))
   for name in ('Adam','Manual','Origin','FixedSecant'):
    d=np.array([np.mean([r[8] for r in rows if r[0]==s and r[1]==n and r[3]==shift and r[4]=='Secant'])-np.mean([r[8] for r in rows if r[0]==s and r[1]==n and r[3]==shift and r[4]==name]) for s in range(6)]);print('paired',n,shift,name,d.mean(),d.std(ddof=1)/np.sqrt(6))
 print('training',[(n,np.mean([v for k,v in traincost if k==n])) for n in (20,80)]);print('runtime',perf_counter()-start)
if __name__=='__main__':main()