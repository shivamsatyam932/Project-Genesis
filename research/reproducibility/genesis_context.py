import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,time
from pathlib import Path
start=time.perf_counter()
N=16; G=18; K=5; S=12
methods=['context_adaptive','context_frozen','fixed_scale','adam']
def task(seed,h,domain):
 r=np.random.default_rng(seed); T=r.normal(size=(8,12))/3;b=r.normal(size=12);p=np.r_[r.normal(size=8*h)/3,r.normal(size=h)*.1/np.sqrt(h)]
 def data(n,shift):
  x=r.normal(size=(n,8))*np.linspace(.7,1.3,8)**shift;z=x@T;y=[np.tanh,np.sin,lambda z:z/(1+abs(z))][domain](z)@b;return x,y
 def grad(p,d):
  x,y=d;w=p[:8*h].reshape(8,h);a=p[8*h:];z=np.tanh(x@w);e=(z@a-y)/len(x);return np.r_[(x.T@(e[:,None]*a*(1-z*z))).ravel(),z.T@e]
 for _ in range(40):p-=.04*grad(p,data(32,0))/max(1,h/12)
 return p,grad,[data(24,1) for _ in range(S)],data(96,1),data(128,2)
def score(t,q,method,h,test=False):
 p,grad,bs,val,hold=t;p=p.copy();m=np.zeros_like(p);v=m.copy()
 for i,d in enumerate(bs,1):
  g=grad(p,d);m=.9*m+.1*g;v=.99*v+.01*g*g;u=m/(1-.9**i)/(np.sqrt(v/(1-.99**i))+1e-6)
  if method!='adam':
   f=np.stack([np.tanh(u),np.tanh(g*10),np.tanh(m*10)],1);u=u+np.tanh(np.tanh(f@q[1:13].reshape(3,4))@q[13:17])
  context=np.array([np.log(h/12),np.clip(np.log(np.sqrt(np.mean(g*g))+1e-8),-8,4),np.clip(np.log(np.sqrt(np.mean(p*p))+1e-8),-8,4)])
  adjustment=np.clip(q[17:]@context,-5,3) if method.startswith('context') else -.5*np.log(h/12)
  p-=np.exp(q[0]+adjustment)*u
 x,y=hold if test else val;return float(np.mean((np.tanh(x@p[:8*h].reshape(8,h))@p[8*h:]-y)**2)/max(np.mean(y*y),1e-9))
rows=[]
for seed in range(N):
 r=np.random.default_rng(45000+seed);initial=np.r_[np.log(.02),r.normal(0,.1,16),-.5,0.,0.];noise=r.normal(size=(G,4,20));widths=r.permutation([12,128]*9);domains=r.permutation([0,1]*9)
 cache=[task(1200000+seed*100+j,int(h),int(domains[j])) for j,h in enumerate(widths)]
 tests={h:[task(1300000+seed*100+j,h,2) for j in range(4)] for h in [32,512]}
 for method in methods:
  q=initial.copy();mem=np.zeros(20);a=.5;hist=[]
  for j,h in enumerate(widths):
   n=noise[j].copy();n[:2]+=a*mem;pool=q+.2*np.vstack([np.zeros(20),n]);pool[:,0]=np.clip(pool[:,0],-7,-2);pool[:,1:17]=np.clip(pool[:,1:17],-2,2);pool[:,17:]=np.clip(pool[:,17:],-1,1)
   if not method.startswith('context'):pool[:,17:]=initial[17:]
   if method=='adam':pool[:,1:17]=0
   ls=np.array([score(cache[j],v,method,int(h)) for v in pool]);w=ls.argmin();mem=np.clip(.8*mem+.2*(pool[w]-q)/.2,-1,1);q=pool[w].copy()
   if method in ['context_adaptive','fixed_scale']:a=float(np.clip(a+.5*(ls[3:].min()-ls[1:3].min())/(ls[0]+1e-9),0,1))
   hist.append(a)
  for h,ts in tests.items():
   vals=[score(t,q,method,h,True) for t in ts];rows.append(dict(seed=seed,method=method,width=h,final=float(np.mean(vals)),tasks=vals,optimizer=q.tolist(),policy=hist))
summary={}
for h in [32,512]:
 a={m:np.array([x['final'] for x in rows if x['width']==h and x['method']==m]) for m in methods};summary[h]={'means':{m:float(v.mean()) for m,v in a.items()},'paired':{}}
 for m in methods[1:]:
  d=a[m]-a[methods[0]];e=2.13145*d.std(ddof=1)/np.sqrt(N);summary[h]['paired'][m]=[float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(summary=summary,rows=rows,seconds=time.perf_counter()-start,updates_per_arm_seed=(G*K+8)*S,pretraining_updates=N*(G+8)*40)
Path(__file__).with_suffix('.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'})
