import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); anc=json.loads(P.with_name('genesis_gate152.json').read_text())['rows']; names=['mean','risk_fixed','risk_adaptive']; rows=[];calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
for i in range(6):
 rng=np.random.default_rng(153000+i);q0=np.array(anc[i%len(anc)]['optimizers']['standard']);qs={m:q0.copy() for m in names};mem={m:np.zeros(23) for m in names};rad={m:np.full(23,.04) for m in names};hist={m:[] for m in names}; threshold={m:.5 for m in names}
 for k in range(4):
  widths=[16,40,64,88,24,72];ds=[task(153000000+i*10000+k*100+j,h,j%3) for j,h in enumerate(widths)];tasks+=6;z=rng.normal(size=(8,23))
  for m in names:
   q=qs[m];n=z.copy();n[:4]+=mem[m];pool=np.clip(q+rad[m]*n*scale,lo,hi);L=np.array([[evaluate(d,p,h) for p in np.vstack([q,pool])] for d,h in zip(ds,widths)]);calls+=L.size;rat=L/L[:,0,None];j=int(rat[:2,1:].mean(0).argmin());v=rat[2:,j+1]; gate=v; risk=0 if m=="mean" else threshold[m]; accept=bool(gate.mean()+risk*np.maximum(gate-1,0).mean()<.995 and gate.max()<=1.03 and rat[:2,j+1].mean()<1)
   if accept:qs[m]=pool[j].copy()
   reward=1-rat[2:4,1:].mean(0);w=reward-reward.mean();w=w/max(np.linalg.norm(w),1e-9);proposal=np.clip(.7*mem[m]+.3*(w@n),-1,1)
   mem[m]=proposal
   if m=='risk_adaptive':threshold[m]=float(np.clip(threshold[m]+.25*(float(np.mean(v>1))-.25),0,2))
   
   hist[m].append(dict(accepted=accept,threshold=threshold[m],validation_ratios=v.tolist(),radius=rad[m].tolist(),direction_norm=float(np.linalg.norm(mem[m]))))
 rec={m:[] for m in names}
 for k in range(6):
  h=[20,44,76,112][k%4];d=task(353000000+i*100+k,h,k%3);tasks+=1;b=evaluate(d,q0,h,True);calls+=1
  for m in names:rec[m].append(float(100*(1-evaluate(d,qs[m],h,True)/b)));calls+=1
 rec.update(seed=153000+i,optimizers={m:q.tolist() for m,q in qs.items()},direction={m:q.tolist() for m,q in mem.items()},history=hist);rows.append(rec)
a={m:np.array([np.mean(r[m]) for r in rows]) for m in names}
def ci(d):
 e=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));return [float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(means={m:ci(v) for m,v in a.items()},paired={m+'-'+b:ci(a[m]-a[b]) for m in names for b in names if m!=b},accepted={m:sum(h['accepted'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v<0 for r in rows for v in r[m]) for m in names},calls=calls,tasks=tasks,updates=calls*12+tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'})