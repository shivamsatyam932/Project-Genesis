import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
S=36; start=time.perf_counter(); names=['fixed','adaptive','random_restart']; rows=[]; calls=tasks=updates=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
def run(d,q,h,test=False):
 global calls,updates
 calls+=1;updates+=len(d[2]);return evaluate(d,q,h,test)
for i in range(8):
 rng=np.random.default_rng(156000+i);q0=np.r_[np.log(.02),rng.normal(0,.1,16),-.5,0,0,np.log(.1),np.log(.01),np.log(1e-6)];qs={m:q0.copy() for m in names};mem=np.zeros(23);hist={m:[] for m in names}
 for k in range(4):
  widths=[16,40,64,88];ds=[task(156000000+i*10000+k*100+j,h,j%2) for j,h in enumerate(widths)];tasks+=4;z=rng.normal(size=(6,23))
  for m in names:
   q=qs[m];n=z.copy();base=q0 if m=='random_restart' else q
   if m=='adaptive':n[:3]+=mem
   pool=np.clip(base+.08*n*scale,lo,hi);L=np.array([[run(d,p,h) for p in np.vstack([q,pool])] for d,h in zip(ds,widths)]);rat=L/L[:,0:1];j=int(rat[:2,1:].mean(0).argmin());gate=rat[2:,j+1];accept=bool(gate.mean()<.995 and gate.max()<=1.03 and rat[:2,j+1].mean()<1)
   if accept:qs[m]=pool[j].copy()
   if m=='adaptive':
    r=1-rat[2:,1:].mean(0);r-=r.mean();r/=max(np.linalg.norm(r),1e-9);mem=np.clip(.7*mem+.3*(r@n),-1,1)
   hist[m].append(dict(accepted=accept,losses=L.tolist(),selected=j,policy=mem.tolist() if m=='adaptive' else None))
 rec={m:[] for m in names};raw=[]
 for k in range(6):
  h=[20,44,76,112][k%4];d=task(356000000+i*100+k,h,2);tasks+=1;b=run(d,q0,h,True);r={'ancestor':b}
  for m in names:
   r[m]=run(d,qs[m],h,True);rec[m].append(100*(1-r[m]/b))
  raw.append(r)
 rec.update(seed=156000+i,initial=q0.tolist(),optimizers={m:q.tolist() for m,q in qs.items()},policy=mem.tolist(),history=hist,heldout_raw=raw);rows.append(rec)
a={m:np.array([np.mean(r[m]) for r in rows]) for m in names}
def ci(d):
 e=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));return [float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(means={m:ci(v) for m,v in a.items()},paired={m:ci(a['adaptive']-a[m]) for m in names if m!='adaptive'},accepted={m:sum(h['accepted'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v<0 for r in rows for v in r[m]) for m in names},calls=calls,tasks=tasks,updates=updates,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'})
