import numpy as np,time
from scipy.stats import t
start=time.perf_counter(); rows=[]
# Source-pretrained feature subspace; target tasks may violate it.
# All methods solve the same 20-dimensional ridge system, with different prior penalties.
for seed in range(24):
 r=np.random.default_rng(55000+seed); d=20; k=5
 U=np.linalg.qr(r.normal(size=(d,d)))[0]; W=U[:,:k]@r.normal(size=(k,160))+.15*r.normal(size=(d,160)); P=np.linalg.svd(W,full_matrices=False)[0][:,:k]; Q=P@P.T; I=np.eye(d)
 for shift in [0,.5,1]:
  for task in range(20):
   a=U[:,:k]@r.normal(size=k); b=U[:,k:]@r.normal(size=d-k); w=np.sqrt(1-shift)*a/np.linalg.norm(a)+np.sqrt(shift)*b/np.linalg.norm(b)
   X=r.normal(size=(64,d)); y=X@w+.25*r.normal(size=64); T=r.normal(size=(256,d)); truth=T@w>0
   for n in [8,16,32,64]:
    x=X[:n]; z=y[:n]; G=x.T@x; h=x.T@z
    # Evidence from cross-subspace correlation on same training data, no target test labels.
    ratio=np.linalg.norm((I-Q)@h)**2/(np.linalg.norm(h)**2+1e-12)
    for name,pen in [('scratch',I),('transfer',.25*Q+8*(I-Q)),('moderate',.5*Q+2*(I-Q)),('gated',(.25*Q+8*(I-Q)) if ratio<.45 else I)]:
     v=np.linalg.solve(G+pen,h); rows.append((seed,shift,n,name,np.mean((T@v>0)==truth)))
import pandas as pd
f=pd.DataFrame(rows,columns=['seed','shift','n','method','accuracy']); f.to_csv('/mnt/data/genesis_055_raw.csv',index=False)
print(f.groupby(['shift','n','method']).accuracy.mean().unstack().round(4)); p=f.groupby(['seed','shift','n','method']).accuracy.mean().unstack(); delta=(p.gated-p.scratch).groupby('seed').mean(); print('gated minus scratch',delta.mean(), 'CI',t.interval(.95,len(delta)-1,loc=delta.mean(),scale=delta.std(ddof=1)/np.sqrt(len(delta)))); print('overall',f.groupby('method').accuracy.mean()); print('seconds',time.perf_counter()-start)
