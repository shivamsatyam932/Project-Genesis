from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_controller172.json').read_text())['rows']; base=json.loads(P.with_name('genesis_threshold171.json').read_text())['rows']; names=['learned','frozen','random']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
def make(seed,h,j):
 global tasks
 tasks+=1;return task(seed,h,j%3)
def ev(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
for i,r in enumerate(prior):
 rng=np.random.default_rng(173000+i);q0,mem0,p0=map(np.array,base[i]['checkpoints']['risk']);w0=np.array(r['checkpoints']['learned'][2]);states={m:[q0.copy(),mem0.copy(),w0.copy()] for m in names};hist={m:[] for m in names}
 for k in range(5):
  hs=[24,48,32,64,80,40];ds=[make(173000000+i*10000+k*100+j,h,j) for j,h in enumerate(hs)];z=rng.normal(size=(3,23));future=rng.normal(size=23);pick=rng.random(4)
  for m in names:
   q,mem,w=states[m];n=z.copy();n[:2]+=p0[2]*mem;pool=np.clip(np.vstack([q,q+p0[1]*n*scale]),lo,hi)
   L=np.array([[ev(d,x,h) for x in pool] for d,h in zip(ds[:3],hs[:3])]);A=np.array([ev(d,q0,h) for d,h in zip(ds[:3],hs[:3])]);R=L/L[:,0,None];gain=1-R.mean(0);worst=1-R.max(0);X=np.clip(np.column_stack([np.ones(4),gain*10,worst*10,np.r_[0,np.linalg.norm(n,axis=1)/5]]),-5,5)
   eligible=(gain>.005)&(worst>=-.02)&((L/A[:,None]).mean(0)<=1);eligible[0]=True
   score=pick if m=='random' else gain+X@w;j=int(np.argmax(np.where(eligible,score,-np.inf)))
   # One additional simulated improvement step per candidate, using a separate task.
   nxt=np.clip(pool+p0[1]*future*scale,lo,hi);look=np.array([[ev(ds[3],x,hs[3]),ev(ds[3],y,hs[3])] for x,y in zip(pool,nxt)]);end=np.array([y if l[1]<l[0] else x for x,y,l in zip(pool,nxt,look)]);V=np.array([[ev(d,x,h) for x in end] for d,h in zip(ds[4:],hs[4:])]);target=np.clip(10*(1-(V/V[:,0,None]).mean(0)),-2,2)
   if m=='learned':w=np.clip(w+.04*X.T@(target-X@w)/4,-1,1)
   mem=np.clip(p0[0]*mem+(1-p0[0])*(pool[j]-q)/p0[1],-1,1);states[m]=[pool[j],mem,w];hist[m].append(dict(loss=L.tolist(),ancestral=A.tolist(),lookahead=look.tolist(),reward_loss=V.tolist(),choice=j,weights=w.tolist()))
 raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(373000000+i*100+k,h,k);raw.append(dict(ancestor=ev(d,q0,h,True),**{m:ev(d,states[m][0],h,True) for m in names}))
 rows.append(dict(seed=173000+i,history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.asarray(x);e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in names};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['learned']-a[m]) for m in names[1:]},changed={m:sum(h['choice']!=0 for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v[m]>v['ancestor'] for r in rows for v in r['heldout']) for m in names},calls=calls,tasks=tasks,updates=calls*12,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,separators=(',',':')));print({k:v for k,v in res.items() if k!='rows'})
