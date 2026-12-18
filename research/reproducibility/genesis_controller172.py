from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_threshold171.json').read_text())['rows']; names=['learned','fixed','random']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
def ev(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
for i,r in enumerate(prior):
 rng=np.random.default_rng(172000+i); q0,mem0,p0=map(np.array,r['checkpoints']['risk']); states={m:[q0.copy(),mem0.copy(),np.zeros(4)] for m in names}; hist={m:[] for m in names}
 for k in range(8):
  hs=[24,48,64,80]; ds=[make(172000000+i*10000+k*100+j,h,j%3) for j,h in enumerate(hs)]; z=rng.normal(size=(3,23)); pick=int(rng.integers(4))
  for m in names:
   q,mem,w=states[m]; n=z.copy();n[:2]+=p0[2]*mem;pool=np.clip(np.vstack([q,q+p0[1]*n*scale]),lo,hi)
   L=np.array([[ev(d,x,h) for x in pool] for d,h in zip(ds,hs)]); R=L/L[:,0,None]; gain=1-R[:2].mean(0); worst=1-R[:2].max(0); X=np.column_stack([np.ones(4),gain*10,worst*10,np.r_[0,np.linalg.norm(n,axis=1)/5]]); X=np.clip(X,-5,5)
   eligible=(gain>.005)&(worst>=-.02); eligible[0]=True
   score=gain if m=='fixed' else gain+X@w if m=='learned' else np.eye(4)[pick]; j=int(np.argmax(np.where(eligible,score,-np.inf)))
   target=np.clip((1-R[2:].mean(0))*10,-2,2); pred=X@w
   if m=='learned': w=np.clip(w+.08*X.T@(target-pred)/4,-1,1)
   mem=np.clip(p0[0]*mem+(1-p0[0])*(pool[j]-q)/max(p0[1],1e-9),-1,1); states[m]=[pool[j],mem,w];hist[m].append(dict(loss=L.tolist(),choice=j,weights=w.tolist()))
 raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(372000000+i*100+k,h,2);raw.append(dict(ancestor=ev(d,q0,h,True),**{m:ev(d,states[m][0],h,True) for m in names}))
 rows.append(dict(seed=172000+i,history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.asarray(x);e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in names};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['learned']-a[m]) for m in names[1:]},changed={m:sum(h['choice']!=0 for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v[m]>v['ancestor'] for r in rows for v in r['heldout']) for m in names},calls=calls,tasks=tasks,updates=calls*12,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,separators=(',',':')));print({k:v for k,v in res.items() if k!='rows'})
