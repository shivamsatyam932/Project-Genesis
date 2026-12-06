import numpy as np,time
start=time.perf_counter()
weights=np.array([0,1,4,16])
def batch(seed,rho,scale,n=48):
 r=np.random.default_rng(seed); d=16
 w=r.normal(size=(n,d-1)); w/=np.linalg.norm(w,axis=1,keepdims=True); w=np.column_stack([np.full(n,rho),w*np.sqrt(1-rho*rho)])
 x=r.normal(size=(n,64,d)); x[:,:,0]*=scale; t=r.normal(size=(n,128,d)); y=np.where(np.einsum('nmd,nd->nm',x,w)>0,1,-1); z=np.einsum('nmd,nd->nm',t,w)>0
 a=np.arange(n); out=[]
 for weight in weights:
  C=np.broadcast_to(np.eye(d),(n,d,d)).copy(); p=np.zeros((n,d)); used=np.zeros((n,64),bool); scores=[]
  for j in range(16):
   v=np.einsum('nij,nmj->nmi',C,x); q=np.sum(v*x,axis=2); s=(np.sum(v*v,axis=2)+weight*v[:,:,0]**2)/(1+q)
   idx=np.argmax(np.where(used,-np.inf,s),axis=1); used[a,idx]=True; p+=x[a,idx]*y[a,idx,None]; u=v[a,idx]; C-=u[:,:,None]*u[:,None,:]/(1+q[a,idx,None,None])
   if j in (7,15): scores.append(((np.einsum('nd,nmd->nm',p,t)>0)==z).mean())
  out.append(scores)
 return np.array(out).T*100
rows=[]; choices=[]
for seed in range(6800,6808):
 # Calibration uses only extreme alignments and scales 1,3; route by observable pool variance.
 cal=np.array([[batch(seed*1000+i*10+j,r,s) for j,s in enumerate((1,3))] for i,r in enumerate((-.8,0,.8))])
 global_idx=cal.mean((0,1,2)).argmax(); route=cal.mean((0,2)).argmax(axis=1); choices.append([global_idx,*route])
 test=np.array([[batch(seed*1000+100+i*10+j,r,s) for j,s in enumerate((1,2,4))] for i,r in enumerate((-.8,-.4,0,.4,.8))])
 # Scale is observable from unlabeled pool, but here the generator scale is supplied: oracle context limitation.
 global_score=test[...,global_idx]; routed=np.stack([test[:,j,:,route[int(s>1.5)]] for j,s in enumerate((1,2,4))],axis=1)
 rows.append(np.concatenate([test,global_score[...,None],routed[...,None]],axis=-1))
rows=np.array(rows); print('columns weights 0,1,4,16, calibrated global, calibrated route'); print('overall',rows.mean((0,1,2,3))); print('by labels',rows.mean((0,1,2))); print('by scale',rows.mean((0,1,3))); print('by rho',rows.mean((0,2,3))); print('choices indices',choices); delta=(rows[...,5]-rows[...,4]).mean((1,2,3)); print('route-global pp and SE',delta.mean(),delta.std(ddof=1)/np.sqrt(len(delta))); print('seconds',time.perf_counter()-start)
