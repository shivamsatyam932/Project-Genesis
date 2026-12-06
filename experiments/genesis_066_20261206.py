import numpy as np,time
start=time.perf_counter()
def batch(r,rho,n=256):
 d=16; w=r.normal(size=(n,d-1)); w/=np.linalg.norm(w,axis=1,keepdims=True); w=np.column_stack([np.full(n,rho),w*np.sqrt(1-rho*rho)])
 x=r.normal(size=(n,64,d)); y=np.where(np.einsum('nmd,nd->nm',x,w)>0,1,-1); t=r.normal(size=(n,128,d)); z=np.einsum('nmd,nd->nm',t,w)>0
 out=[]; a=np.arange(n); random=r.random((n,64)); source=abs(x[:,:,0]); norm=np.linalg.norm(x,axis=2)
 for mode in range(4):
  p=np.zeros((n,d)); used=np.zeros((n,64),bool); scores=[]
  for j in range(16):
   if mode==0: s=random
   elif mode==1: s=source
   elif mode==2: s=norm
   else:
    # Sequentially estimate direction compatibility, then target orthogonal information.
    align=abs(p[:,0])/(np.linalg.norm(p,axis=1)+1e-9)
    s=np.where((j<2)|(align[:,None]>.45),source,norm)
   idx=np.argmax(np.where(used,-np.inf,s),axis=1); used[a,idx]=True; p+=x[a,idx]*y[a,idx,None]
   if j in (7,15): scores.append(((np.einsum('nd,nmd->nm',p,t)>0)==z).mean())
  out.append(scores)
 return np.array(out).T
rows=np.array([[batch(np.random.default_rng(seed*10+i),rho) for i,rho in enumerate((-.8,0,.8,-.4,.4))] for seed in range(6600,6612)])*100
print('rho rows -0.8,0,0.8,-0.4,0.4; columns random,source,norm,sequential; each row 8 then 16 labels')
print(rows.mean(0).round(4)); print('overall',rows.mean((0,1,2)).round(4)); delta=(rows[:,:,:,3]-rows[:,:,:,1]).mean((1,2)); print('sequential-source pp, SE',delta.mean(),delta.std(ddof=1)/np.sqrt(12)); print('seconds',time.perf_counter()-start)
