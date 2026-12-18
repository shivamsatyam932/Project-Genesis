import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_risk170.json').read_text())['rows']; S=12
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
names=['risk','adaptive','random','mean']; rows=[]; calls=tasks=0
def ev(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
for i,r in enumerate(prior):
 rng=np.random.default_rng(171000+i); q0=np.array(r['checkpoints']['risk'][0]); m0=np.array(r['checkpoints']['risk'][1]); p0=np.array(r['checkpoints']['risk'][2]); states={m:(q0.copy(),m0.copy(),p0.copy()) for m in names}; history={m:[] for m in names}; threshold=.005; tolerance=.02
 for k in range(5):
  hs=[24,48,32,64,80]; ds=[make(171000000+i*10000+k*100+j,h,j%3) for j,h in enumerate(hs)]; z=rng.normal(size=(3,23)); delta=rng.normal(size=(2,3))*[.15,.025,.3]; pick=int(rng.integers(3))
  for m in names:
   q,mem,p=states[m]; policies=np.clip(np.vstack([p,p+delta]),[.1,.02,0],[.95,.16,2]); branches=[]; raw=[]
   for retention,step,bias in policies:
    n=z.copy();n[:2]+=bias*mem; pool=np.clip(np.vstack([q,q+step*n*scale]),lo,hi); L=np.array([[ev(d,x,h) for x in pool] for d,h in zip(ds[:2],hs[:2])]);rat=L/L[:,0,None];j=int(rat[0].argmin());j=j if rat[1,j]<.995 else 0; rr=1-rat[1,1:];rr-=rr.mean();rr/=max(np.linalg.norm(rr),1e-9); branches.append((pool[j],np.clip(retention*mem+(1-retention)*(rr@n),-1,1)));raw.append(L.tolist())
   V=np.array([[ev(d,x,h) for x in [q,q0]+[b[0] for b in branches]] for d,h in zip(ds[2:],hs[2:])]); R=V[:,2:]/V[:,0,None]; A=V[:,2:]/V[:,1,None]; j=int(np.argmin(R.mean(0))) if m=='mean' else int(np.argmin(R.mean(0)+.5*np.maximum(R-1,0).max(0))) if m in ('risk','adaptive') else pick if m=='random' else 0
   margin=threshold if m=='adaptive' else .005; tol=tolerance if m=='adaptive' else .02
   ok=bool(R[:,j].mean()<1-margin and R[:,j].max()<=1+tol and A[:,j].mean()<=1) if m in ('risk','adaptive') else True
   if m=='adaptive':
    threshold=float(np.clip(threshold*(1.2 if ok else .8),.001,.02)); tolerance=float(np.clip(tolerance*(.85 if ok else 1.15),.005,.05))
   if ok: states[m]=(*branches[j],policies[j])
   history[m].append(dict(policies=policies.tolist(),selection=raw,validation=V.tolist(),chosen=j,accepted=ok,changed=bool(ok and np.any(branches[j][0]!=q)),margin=margin,tolerance=tol))
 gains={m:[] for m in names}; raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(371000000+i*100+k,h,2);b=ev(d,q0,h,True);rec={'ancestor':b}
  for m in names:
   rec[m]=ev(d,states[m][0],h,True);gains[m].append(100*(1-rec[m]/b))
  raw.append(rec)
 rows.append(dict(seed=171000+i,ancestor=q0.tolist(),initial_policy=p0.tolist(),initial_memory=m0.tolist(),checkpoints={m:[x.tolist() for x in s] for m,s in states.items()},history=history,final_threshold=threshold,final_tolerance=tolerance,heldout_raw=raw,gains=gains))
def ci(x):
 x=np.asarray(x);e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean(r['gains'][m]) for r in rows]) for m in names};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['adaptive']-a[m]) for m in names if m!='adaptive'},changed={m:sum(h['changed'] for r in rows for h in r['history'][m]) for m in names},accepted={m:sum(h['accepted'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(g<0 for r in rows for g in r['gains'][m]) for m in names},calls=calls,tasks=tasks,updates=calls*S,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,separators=(',',':')));print({k:v for k,v in res.items() if k!='rows'})
