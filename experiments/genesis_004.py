import numpy as np
from sklearn.tree import DecisionTreeClassifier
from time import perf_counter
T=60; rates=np.array([.01,.03,.1,.3,.7]); configs=[('sgd',v) for v in rates]+[('momentum',v) for v in [.003,.01,.03,.1]]+[('adam',v) for v in [.01,.03,.1,.3]]+[('rms',v) for v in [.01,.03,.1]]
def tasks(seed,n,family):
 r=np.random.default_rng(seed); d=20; scale=np.exp(r.uniform(-2,2,(n,1))); cond=np.exp(r.uniform(0,5,(n,1))); a=scale*cond**np.linspace(-1,0,d); x=r.normal(size=(n,d)); b=r.uniform(0,.1,(n,1)) if family==1 else np.zeros((n,1)); Q=np.linalg.qr(r.normal(size=(n,d,d)))[0] if family==2 else np.broadcast_to(np.eye(d),(n,d,d));
 def fg(z):
  u=np.einsum('nij,nj->ni',Q,z); return np.sum(a*u*u/2+b*u**4/4,axis=1),np.einsum('nji,nj->ni',Q,a*u+b*u**3)
 initial,g=fg(x); X=np.column_stack([np.linalg.norm(g,axis=1)/np.linalg.norm(x,axis=1),np.max(abs(g),axis=1)/np.linalg.norm(g,axis=1)]); losses=[]; hits=[]
 for method,lr in configs:
  z=x.copy(); m=np.zeros_like(z); v=m.copy(); hit=np.full(n,T+1); grad=g.copy()
  for t in range(1,T+1):
   if method=='sgd': step=grad
   elif method=='momentum': m=.9*m+grad; step=m
   elif method=='adam':
    m=.9*m+.1*grad; v=.999*v+.001*grad**2; step=(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
   else:
    v=.9*v+.1*grad**2; step=grad/(np.sqrt(v)+1e-8)
   z=np.clip(z-lr*step,-1e6,1e6); loss,grad=fg(z); ratio=loss/initial; hit[(ratio<.01)&(hit==T+1)]=t
  losses.append(ratio); hits.append(hit)
 return X,np.array(losses).T,np.array(hits).T

def main():
 start=perf_counter(); out=[]
 for s in range(10):
  X,L,H=tasks(s,300,0); score=np.log10(np.maximum(L,1e-15)); fixed=[np.arange(len(configs))[sl][score[:,sl].mean(0).argmin()] for sl in [slice(0,5),slice(5,9),slice(9,13),slice(13,16),slice(None)]]
  models=[DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,random_state=s).fit(X[:n],score[:n].argmin(1)) for n in [30,100,300]]
  for f in range(3):
   xx,ll,hh=tasks(1000+10*s+f,100,f); idx=np.arange(100); choices=[np.full(100,k) for k in fixed]+[m.predict(xx) for m in models]
   for k,c in enumerate(choices):
    h=hh[idx,c]; out.append([s,f,k,(h<=T).mean(),h.mean(),np.log10(np.maximum(ll[idx,c],1e-15)).mean()])
 a=np.array(out)
 for f in range(3):
  print('family',f)
  for k in range(8):
   v=a[(a[:,1]==f)&(a[:,2]==k),3:]; print(k,np.round(v.mean(0),4))
  d=a[(a[:,1]==f)&(a[:,2]==7),3]-a[(a[:,1]==f)&(a[:,2]==4),3]; print('paired diff',d.mean(),d.std(ddof=1)/np.sqrt(10))
 print('runtime',perf_counter()-start)
if __name__=='__main__': main()