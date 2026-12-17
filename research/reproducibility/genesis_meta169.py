import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); S=12
prior=json.loads(P.with_name('genesis_cumulative168.json').read_text())['rows']
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
names=['evolved','random','frozen']; calls=tasks=0; rows=[]
def ev(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
def branch(q,mem,policy,ds,hs,z):
 retention,step,bias=policy;n=z.copy();n[:2]+=bias*mem
 pool=np.clip(np.vstack([q,q+step*n*scale]),lo,hi)
 L=np.array([[ev(d,p,h) for p in pool] for d,h in zip(ds,hs)])
 rat=L/L[:,0,None];j=int(rat[0].argmin());ok=j>0 and rat[1,j]<.995
 rr=1-rat[1,1:];rr-=rr.mean();rr/=max(np.linalg.norm(rr),1e-9)
 return pool[j if ok else 0].copy(),np.clip(retention*mem+(1-retention)*(rr@n),-1,1),L.tolist()
for i,r in enumerate(prior):
 rng=np.random.default_rng(169000+i);q0=np.array(r['optimizers']['adaptive']);m0=np.array(r['policies']['adaptive']);initial=np.array([.7,.08,1.]);qs={m:q0.copy() for m in names};ms={m:m0.copy() for m in names};ps={m:initial.copy() for m in names};hist={m:[] for m in names}
 for k in range(5):
  hs=[24,48];ds=[make(169000000+i*10000+k*100+j,h,j) for j,h in enumerate(hs)];vh=72;vd=make(169000000+i*10000+k*100+2,vh,1);z=rng.normal(size=(3,23));delta=rng.normal(size=(2,3))*[.15,.035,.3];pick=int(rng.integers(3))
  for m in names:
   base=ps[m] if m=='evolved' else initial
   policies=np.clip(np.vstack([base,base+delta]),[.1,.02,0],[.95,.16,2]);branches=[branch(qs[m],ms[m],p,ds,hs,z) for p in policies];loss=[ev(vd,b[0],vh) for b in branches];j=int(np.argmin(loss)) if m=='evolved' else pick if m=='random' else 0
   qs[m],ms[m],_=branches[j];ps[m]=policies[j].copy();hist[m].append(dict(policies=policies.tolist(),loss=loss,chosen=j,branch_losses=[b[2] for b in branches],optimizer=qs[m].tolist(),memory=ms[m].tolist()))
 raw=[];gains={m:[] for m in names}
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(369000000+i*100+k,h,2);b=ev(d,q0,h,True);rec={'ancestor':b}
  for m in names:
   rec[m]=ev(d,qs[m],h,True);gains[m].append(100*(1-rec[m]/b))
  raw.append(rec)
 rows.append(dict(seed=169000+i,ancestor=q0.tolist(),initial_memory=m0.tolist(),optimizers={m:q.tolist() for m,q in qs.items()},memory={m:q.tolist() for m,q in ms.items()},policies={m:q.tolist() for m,q in ps.items()},history=hist,heldout_raw=raw,gains=gains))
def ci(x):
 x=np.asarray(x);e=t.ppf(1-.05/10,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean(r['gains'][m]) for r in rows]) for m in names}
res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['evolved']-a[m]) for m in ['random','frozen']},harm={m:sum(g<0 for r in rows for g in r['gains'][m]) for m in names},calls=calls,tasks=tasks,updates=calls*S,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows)
P.with_suffix('.json').write_text(json.dumps(res,separators=(',',':')));print({k:v for k,v in res.items() if k!='rows'})