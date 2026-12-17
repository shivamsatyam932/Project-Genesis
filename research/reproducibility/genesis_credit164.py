import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); S=12
prior=json.loads(P.with_name('genesis_delayed163.json').read_text())['rows']
names=['fixed','random','bandit','fresh','multigen']; rows=[]; calls=updates=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
strategies=[(.04,.03),(.08,.06),(.12,.10)]
def run(d,q,h,test=False):
 global calls,updates
 calls+=1;updates+=len(d[2]);return evaluate(d,q,h,test)
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
for i,old in enumerate(prior):
 rng=np.random.default_rng(164000+i);q0=np.array(old['optimizers']['fixed']);m0=np.array(old['policies']['fixed']);qs={m:q0.copy() for m in names};mem={m:m0.copy() for m in names};hist={m:[] for m in names}; values={m:np.zeros(3) for m in names};counts={m:np.zeros(3) for m in names}
 aw=[24,72];anchors=[make(164900000+i*100+j,h,j%2) for j,h in enumerate(aw)];ab=np.array([run(d,q0,h) for d,h in zip(anchors,aw)])
 pending={m:[] for m in names}
 for k in range(9):
  widths=[16,40,64,88];ds=[make(164000000+i*10000+k*100+j,h,j%2) for j,h in enumerate(widths)];z=rng.normal(size=(6,23));u=rng.random();random_arm=int(rng.integers(3))
  fresh=[make(164800000+i*10000+k*100+j,h,j%2) for j,h in enumerate([32,80])]
  for m in names:
   pass
   a=1 if m=='fixed' else random_arm if m=='random' or u<.2 else int(np.argmax(values[m]+.02/np.sqrt(1+counts[m])))
   step,tol=strategies[a];q=qs[m];n=z.copy();n[:3]+=mem[m];pool=np.clip(q+step*n*scale,lo,hi);L=np.array([[run(d,p,h) for p in np.vstack([q,pool])] for d,h in zip(ds,widths)]);rat=L/L[:,0:1];j=int(rat[:2,1:].mean(0).argmin());gate=rat[2:,j+1];ar=np.array([run(d,pool[j],h) for d,h in zip(anchors,aw)])/ab
   accept=bool(gate.mean()<.995 and gate.max()<=1+tol and rat[:2,j+1].mean()<1 and ar.mean()<=1+tol/3 and ar.max()<=1+tol)
   reward=float(np.clip(1-gate.mean(),-.25,.25)) if accept else 0.
   future=[run(d,p,h) for d,h in zip(fresh,[32,80]) for p in [q,pool[j]]]
   delayed=float(np.clip(1-np.mean(np.array(future[1::2])/np.array(future[::2])),-.25,.25)) if accept else 0.
   if m=='fresh':reward=delayed
   if accept:qs[m]=pool[j].copy()
   # Credit a decision two generations later using fresh tasks and its saved parent.
   pending[m].append((a,q.copy()))
   oldarm,oldq=pending[m][max(0,k-2)]
   later=[run(d,p,h) for d,h in zip(fresh,[32,80]) for p in [oldq,qs[m]]]
   longreward=float(np.clip(1-np.mean(np.array(later[1::2])/np.array(later[::2])),-.25,.25))
   if m=='multigen':
    if k>=2:
     counts[m][oldarm]+=1;values[m][oldarm]+=(longreward-values[m][oldarm])/counts[m][oldarm]
   else:
    counts[m][a]+=1;values[m][a]+=(reward-values[m][a])/counts[m][a]
   r=1-rat[2:,1:].mean(0);r-=r.mean();r/=max(np.linalg.norm(r),1e-9);mem[m]=np.clip(.7*mem[m]+.3*(r@n),-1,1)
   hist[m].append(dict(arm=a,accepted=accept,reward=reward,fresh_losses=future,long_losses=later,long_reward=longreward,credited_arm=oldarm,losses=L.tolist(),anchor_ratios=ar.tolist(),selected=j,policy=mem[m].tolist(),optimizer=qs[m].tolist(),values=values[m].tolist(),counts=counts[m].tolist()))
 rec={m:[] for m in names};raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(364000000+i*100+k,h,2);b=run(d,q0,h,True);r={'ancestor':b}
  for m in names:r[m]=run(d,qs[m],h,True);rec[m].append(100*(1-r[m]/b))
  raw.append(r)
 rec.update(seed=164000+i,initial=q0.tolist(),initial_policy=m0.tolist(),optimizers={m:q.tolist() for m,q in qs.items()},policies={m:v.tolist() for m,v in mem.items()},history=hist,heldout_raw=raw,anchor_baseline=ab.tolist());rows.append(rec)
a={m:np.array([np.mean(r[m]) for r in rows]) for m in names}
def ci(d):
 e=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));return [float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(means={m:ci(v) for m,v in a.items()},paired={m:ci(a['multigen']-a[m]) for m in names if m!='multigen'},accepted={m:sum(h['accepted'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v<0 for r in rows for v in r[m]) for m in names},calls=calls,tasks=tasks,updates=updates,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'})