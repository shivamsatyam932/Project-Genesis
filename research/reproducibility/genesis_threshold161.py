import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); S=36
prior=json.loads(P.with_name('genesis_rotating160.json').read_text())['rows']
names=['strict','relaxed','adaptive']; rows=[]; calls=updates=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
def run(d,q,h,test=False):
 global calls,updates
 calls+=1;updates+=len(d[2]);return evaluate(d,q,h,test)
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
for i,old in enumerate(prior):
 rng=np.random.default_rng(161000+i);q0=np.array(old['optimizers']['rotating']);m0=np.array(old['policies']['rotating']);qs={m:q0.copy() for m in names};mem={m:m0.copy() for m in names};hist={m:[] for m in names}
 widths=[16,40,64,88]; aw=[24,72]; anchors=[make(161900000+i*100+j,h,j%2) for j,h in enumerate(aw)]; ab=np.array([run(d,q0,h) for d,h in zip(anchors,aw)])
 threshold={m:.03 for m in names}
 for k in range(6):
  rw=[32,80]; rotating=[make(461000000+i*10000+k*100+j,h,j%2) for j,h in enumerate(rw)]; rb=np.array([run(d,q0,h) for d,h in zip(rotating,rw)])
  ds=[make(161000000+i*10000+k*100+j,h,j%2) for j,h in enumerate(widths)];z=rng.normal(size=(6,23))
  for m in names:
   q=qs[m];n=z.copy();n[:3]+=mem[m];pool=np.clip(q+.08*n*scale,lo,hi);L=np.array([[run(d,p,h) for p in np.vstack([q,pool])] for d,h in zip(ds,widths)]);rat=L/L[:,0:1];j=int(rat[:2,1:].mean(0).argmin());gate=rat[2:,j+1];ar=np.array([run(d,pool[j],h) for d,h in zip(anchors,aw)])/ab;rr=np.array([run(d,pool[j],h) for d,h in zip(rotating,rw)])/rb;tol=0.03 if m=='strict' else (0.10 if m=='relaxed' else threshold[m]);accept=bool(gate.mean()<.995 and gate.max()<=1+tol and rat[:2,j+1].mean()<1 and ar.mean()<=1+tol/3 and ar.max()<=1+tol and rr.mean()<=1+tol/3 and rr.max()<=1+tol)
   if m=='adaptive': threshold[m]=float(np.clip(tol+(.008 if not accept else -.015),.015,.10))
   if accept:qs[m]=pool[j].copy()
   if True:
    r=1-rat[2:,1:].mean(0);r-=r.mean();r/=max(np.linalg.norm(r),1e-9);mem[m]=np.clip(.7*mem[m]+.3*(r@n),-1,1)
   hist[m].append(dict(threshold=tol,next_threshold=threshold[m],accepted=accept,losses=L.tolist(),anchor_ratios=ar.tolist(),rotating_ratios=rr.tolist(),selected=j,policy=mem[m].tolist(),optimizer=qs[m].tolist()))
 rec={m:[] for m in names};raw=[]
 for k in range(9):
  h=[20,44,76,112][k%4];d=make(361000000+i*100+k,h,2);b=run(d,q0,h,True);r={'ancestor':b}
  for m in names:
   r[m]=run(d,qs[m],h,True);rec[m].append(100*(1-r[m]/b))
  raw.append(r)
 rec.update(seed=161000+i,initial=q0.tolist(),initial_policy=m0.tolist(),optimizers={m:q.tolist() for m,q in qs.items()},policies={m:v.tolist() for m,v in mem.items()},history=hist,heldout_raw=raw,anchor_baseline=ab.tolist());rows.append(rec)
a={m:np.array([np.mean(r[m]) for r in rows]) for m in names}
def ci(d):
 e=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));return [float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(means={m:ci(v) for m,v in a.items()},paired={m:ci(a['adaptive']-a[m]) for m in names if m!='adaptive'},accepted={m:sum(h['accepted'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v<0 for r in rows for v in r[m]) for m in names},calls=calls,tasks=tasks,updates=updates,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'})