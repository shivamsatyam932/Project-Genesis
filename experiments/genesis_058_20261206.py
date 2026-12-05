import numpy as np,time
T=time.perf_counter(); W=np.linspace(-1.5,1.5,31); D=24; K=5
# Each task: noisy labeled support, validation, independent clean test.
def tasks(r,k,n,shift):
 s=r.uniform(-1,1,k) if shift else r.uniform(-.4,1,k)
 v=r.normal(size=(k,D));v[:,0]=0;v/=np.linalg.norm(v,axis=1)[:,None];v*=np.sqrt(1-s*s)[:,None];v[:,0]=s
 x=r.normal(size=(k,n,D));y=np.sign(np.einsum('knd,kd->kn',x,v)+r.normal(0,.3,(k,n)));a=np.einsum('kn,knd->kd',y,x)/n
 def scores(m):
  z=r.normal(size=(k,m,D));q=np.einsum('knd,kd->kn',z,v)>0;base=np.einsum('knd,kd->kn',z,a)
  return ((base[:,:,None]+z[:,:,0,None]*W>0)==q[:,:,None]).mean(1)
 return np.digitize(a[:,0],[-.5,-.2,.2,.5]),scores(16),scores(128)
rows=[]
for seed in range(12):
 for n in (8,32):
  r=np.random.default_rng(seed*100+n); b,_,a=tasks(r,1024,n,False)
  # Offline ranking of candidates by conditional mean source-task accuracy.
  rank=np.array([np.argsort(-a[b==j].mean(0)) for j in range(5)])
  globalrank=np.argsort(-a.mean(0))
  for shift in (False,True):
   b,val,test=tasks(r,512,n,shift); ix=np.arange(len(b))[:,None]
   for name,c in [('random',np.array([r.choice(31,K,replace=False) for _ in b])),('uniform',np.tile([0,7,15,23,30],(len(b),1))),('global',np.tile(globalrank[:K],(len(b),1))),('conditional',rank[b,:K])]:
    chosen=c[np.arange(len(b)),val[ix,c].argmax(1)];rows.append((seed,n,shift,name,test[np.arange(len(b)),chosen].mean()))
   rows.append((seed,n,shift,'scratch',test[:,15].mean()))
for n in (8,32):
 for shift in (False,True):
  print(n,shift, ' '.join(f'{m}={np.mean([x[4] for x in rows if x[1:4]==(n,shift,m)]):.5f}' for m in ['scratch','random','uniform','global','conditional']))
for m in ['scratch','random','uniform','global','conditional']:
 print(m,np.mean([x[4] for x in rows if x[3]==m]))
d=np.array([np.mean([x[4] for x in rows if x[0]==s and x[3]=='conditional'])-np.mean([x[4] for x in rows if x[0]==s and x[3]=='global']) for s in range(12)])
print('conditional-global',d.mean(),'95% halfwidth',2.201*d.std(ddof=1)/np.sqrt(12));print('seconds',time.perf_counter()-T)
