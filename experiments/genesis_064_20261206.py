import numpy as np,time
start=time.perf_counter(); rows=[]
# Pool-based active learning with a frozen synthetic source direction.
# Select eight or sixteen labels; all policies score the same 64-point pool.
for seed in range(6400,6412):
 r=np.random.default_rng(seed); results=[]
 for rho in (.8,0,-.8):
  n=512; d=16; w=r.normal(size=(n,d-1)); w/=np.linalg.norm(w,axis=1,keepdims=True); w=np.column_stack([np.full(n,rho),w*np.sqrt(1-rho*rho)])
  x=r.normal(size=(n,64,d)); y=np.einsum('nmd,nd->nm',x,w)>0
  t=r.normal(size=(n,128,d)); z=np.einsum('nmd,nd->nm',t,w)>0
  for k in (8,16):
   scores=[r.random((n,64)), -abs(x[:,:,0]), abs(x[:,:,0])]
   # Four diagnostic labels, then choose uncertainty or high source leverage
   # using the same pool; diagnostic labels count toward the budget.
   a=np.argsort(scores[0],axis=1)[:,:4]; xx=np.take_along_axis(x,a[:,:,None],axis=1); yy=np.take_along_axis(y,a,axis=1)
   s=(xx[:,:,0]*(2*yy.astype(int)-1)).mean(1)
   adaptive=np.where((abs(s)>.5)[:,None],scores[1],scores[2]).copy(); np.put_along_axis(adaptive,a,-np.inf,axis=1)
   ids=[np.argsort(v,axis=1)[:,-k:] for v in scores]; ids.append(np.concatenate([a,np.argsort(adaptive,axis=1)[:,-(k-4):]],axis=1))
   acc=[]
   for idx in ids:
    xx=np.take_along_axis(x,idx[:,:,None],axis=1); yy=np.take_along_axis(y,idx,axis=1); p=np.einsum('nmd,nm->nd',xx,2*yy.astype(int)-1)/k
    # Fixed evaluator: no test labels used in acquisition or fitting.
    acc.append(((np.einsum('nd,nmd->nm',p,t)>0)==z).mean())
   results.append(acc)
 rows.append(results)
a=np.array(rows)*100; print('rows rho .8,0,-.8 each k 8,16; columns random uncertainty leverage adaptive'); print(a.mean(0).round(4)); print('overall',a.mean((0,1)).round(4)); delta=(a[:,:,3]-a[:,:,0]).mean(1); print('adaptive-random pp, seed SE',delta.mean(),delta.std(ddof=1)/np.sqrt(len(delta))); print('seconds',time.perf_counter()-start)
