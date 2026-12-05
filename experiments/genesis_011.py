import numpy as np
from time import perf_counter
from sklearn.ensemble import RandomForestRegressor
from genesis_004 import tasks,configs

def run(a,x,Q,b,k):
 method,lr=configs[k]; z=x.copy(); m=np.zeros_like(z); v=m.copy()
 def fg(z):
  u=Q@z; return np.sum(a*u*u/2+b*u**4/4),Q.T@(a*u+b*u**3)
 initial,g=fg(z)
 for t in range(1,61):
  if method=='sgd': step=g
  elif method=='momentum': m=.9*m+g; step=m
  elif method=='adam':
   m=.9*m+.1*g; v=.999*v+.001*g*g; step=m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
  else: v=.9*v+.1*g*g; step=g/(np.sqrt(v)+1e-8)
  z=np.clip(z-lr*step,-1e6,1e6); loss,g=fg(z)
  if loss<.01*initial:return t
 return 61

def test(seed,n,f):
 r=np.random.default_rng(seed); d=20; scale=np.exp(r.uniform(-2,2,(n,1))); cond=np.exp(r.uniform(0,5,(n,1))); a=scale*cond**np.linspace(-1,0,d); x=r.normal(size=(n,d)); b=r.uniform(0,.1,(n,1)) if f==1 else np.zeros((n,1)); Q=np.linalg.qr(r.normal(size=(n,d,d)))[0] if f==2 else np.broadcast_to(np.eye(d),(n,d,d)); return list(zip(a,x,Q,b))
def feature(a,x,Q,b):
 u=Q@x; g=Q.T@(a*u+b*u**3); return [np.linalg.norm(g)/np.linalg.norm(x),np.max(abs(g))/np.linalg.norm(g)]
def main():
 rows=[]; overhead=[]
 for s in range(6):
  for n in (40,160):
   t=perf_counter(); X,_,H=tasks(51000+s,n,0); J=10*(H>60)+H/61; label=perf_counter()-t; base=9+J[:,9:13].mean(0).argmin(); fixed=J.mean(0).argmin(); models={}
   for trees in (1,24):
    t=perf_counter(); models[trees]=RandomForestRegressor(n_estimators=trees,max_depth=3,min_samples_leaf=5,random_state=s,n_jobs=1).fit(X,J); overhead.append((n,trees,label,perf_counter()-t))
   for f in range(3):
    data=test(61000+10*s+f,60,f)
    for name in ('Adam','Fixed','Tree','Forest'):
     t=perf_counter(); hits=[]
     for a,x,Q,b in data:
      k=base if name=='Adam' else fixed
      if name in ('Tree','Forest'):
       model=models[1 if name=='Tree' else 24]; xx=np.array([feature(a,x,Q,b)],dtype=np.float32); p=np.array([tr.predict(xx)[0] for tr in model.estimators_]); sel=p.mean(0).argmin(); delta=p[:,base]-p[:,sel]; k=sel if delta.mean()-delta.std()>.25 else base
      hits.append(run(a,x,Q,b,k))
     elapsed=perf_counter()-t; h=np.array(hits); rows.append((s,n,f,name,np.mean(h<=60),h.mean(),elapsed/len(h)*1000))
 for n in (40,160):
  for f in range(3):
   print(n,f,[(name,np.round(np.mean([r[4:] for r in rows if r[1:4]==(n,f,name)],axis=0),4).tolist()) for name in ('Adam','Fixed','Tree','Forest')])
  for trees in (1,24):print('overhead',n,trees,np.mean([r[2:] for r in overhead if r[:2]==(n,trees)],axis=0))
  for name in ('Tree','Forest'):
   d=np.array([np.mean([r[6] for r in rows if r[:2]==(s,n) and r[3]==name])-np.mean([r[6] for r in rows if r[:2]==(s,n) and r[3]=='Adam']) for s in range(6)]); print('paired ms',n,name,d.mean(),d.std(ddof=1)/np.sqrt(6))
if __name__=='__main__':main()