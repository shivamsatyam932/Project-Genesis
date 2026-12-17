import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); S=12
prior=json.loads(P.with_name('genesis_independent167.json').read_text())['rows']
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
names=['fixed','adaptive','random']; steps=[.04,.08,.12]; calls=tasks=0;rows=[]
def run(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
for i,r in enumerate(prior):
 rng=np.random.default_rng(168000+i);q0=np.array(r['optimizers']['fixed']);m0=np.array(r['policies']['fixed']);qs={m:q0.copy() for m in names};mem={m:m0.copy() for m in names};v=np.zeros(3);counts=np.zeros(3);hist={m:[] for m in names};snap={m:[q0.tolist()] for m in names}
 for k in range(8):
  hs=[24,48,72];ds=[make(168000000+i*10000+k*100+j,h,j%2) for j,h in enumerate(hs)];z=rng.normal(size=(3,23));ra=int(rng.integers(3));u=rng.random()
  for m in names:
   a=1 if m=='fixed' else ra if m=='random' or u<.25 else int(np.argmax(v+.02/np.sqrt(1+counts)))
   q=qs[m];n=z.copy();n[:2]+=mem[m];pool=np.clip(np.vstack([q,q+steps[a]*n*scale]),lo,hi)
   L=np.array([[run(d,p,h) for p in pool] for d,h in zip(ds,hs)]);rat=L/L[:,0,None];j=int(rat[0].argmin());ok=j>0 and rat[1,j]<.995 and rat[2,j]<=1.03
   reward=float(np.clip(1-rat[1:,j].mean(),-.25,.25)) if ok else 0.
   if m=='adaptive':
    counts[a]+=1;v[a]+=(reward-v[a])/counts[a]
   rr=1-rat[1:,1:].mean(0);rr-=rr.mean();rr/=max(np.linalg.norm(rr),1e-9);mem[m]=np.clip(.7*mem[m]+.3*(rr@n),-1,1);qs[m]=(pool[j] if ok else q).copy()
   hist[m].append(dict(arm=a,accepted=bool(ok),losses=L.tolist(),reward=reward,optimizer=qs[m].tolist(),policy=mem[m].tolist(),values=v.tolist() if m=='adaptive' else None))
   if k in (3,7):snap[m].append(qs[m].tolist())
 raw=[];gains={m:[[],[]] for m in names}
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(368000000+i*100+k,h,2);b=run(d,q0,h,True);rec={'ancestor':b}
  for m in names:
   rec[m]=[run(d,np.array(q),h,True) for q in snap[m][1:]]
   for j,l in enumerate(rec[m]):gains[m][j].append(100*(1-l/b))
  raw.append(rec)
 rows.append(dict(seed=168000+i,ancestor=q0.tolist(),initial_policy=m0.tolist(),optimizers={m:q.tolist() for m,q in qs.items()},policies={m:q.tolist() for m,q in mem.items()},history=hist,snapshots=snap,heldout_raw=raw,gains=gains))
def ci(x):
 x=np.asarray(x);e=t.ppf(1-.05/6,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([[np.mean(g) for g in r['gains'][m]] for r in rows]) for m in names}
res=dict(means={m:[ci(x[:,j]) for j in range(2)] for m,x in a.items()},paired={m:ci(a['adaptive'][:,1]-a[m][:,1]) for m in ['fixed','random']},increment={m:ci(x[:,1]-x[:,0]) for m,x in a.items()},harm={m:sum(g<0 for r in rows for g in r['gains'][m][1]) for m in names},calls=calls,tasks=tasks,updates=calls*S,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows)
P.with_suffix('.json').write_text(json.dumps(res,separators=(',',':')));print({k:v for k,v in res.items() if k!='rows'})