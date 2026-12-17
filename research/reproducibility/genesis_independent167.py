import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); S=12

lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
names=['fixed','immediate','counterfactual','random','adam_tuned'];steps=[.04,.08,.12];rows=[];calls=tasks=0

def run(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
def make(seed,h,domain):
 global tasks
 tasks+=1;return task(seed,h,domain)
def branch(q,mem,a,z,ds,hs,adam=False):
 n=z.copy();n[:2]+=mem;pool=np.clip(np.vstack([q,q+steps[a]*n*scale]),lo,hi)
 if adam: pool[:,1:20]=0
 L=np.array([[run(d,p,h) for p in pool] for d,h in zip(ds,hs)]);rat=L/L[:,0,None];j=int(rat[0].argmin());accept=j>0 and rat[1,j]<.995 and rat[2,j]<=1.03
 r=1-rat[1:,1:].mean(0);r-=r.mean();r/=max(np.linalg.norm(r),1e-9)
 return (pool[j] if accept else q).copy(),np.clip(.7*mem+.3*(r@n),-1,1),L.tolist(),bool(accept)
for i in range(16):
 rng=np.random.default_rng(167000+i);q0=np.r_[np.log(.02),rng.normal(0,.05,16),-.5,0.,0.,np.log(.1),np.log(.01),np.log(1e-8)];m0=np.zeros(23);qs={m:q0.copy() for m in names};mem={m:m0.copy() for m in names};v={m:np.zeros(3) for m in names};counts={m:np.zeros(3) for m in names};hist={m:[] for m in names}
 qs['adam_tuned'][1:20]=0
 for k in range(4):
  hs=[24,48,72];ds=[make(167000000+i*10000+k*100+j,h,j%2) for j,h in enumerate(hs)];fs=[make(167800000+i*10000+k*100+j,h,j%2) for j,h in enumerate(hs)];z=rng.normal(size=(3,23));zz=rng.normal(size=(3,23));u=rng.random();ra=int(rng.integers(3))
  rs=[make(167900000+i*10000+k*100+j,h,j%2) for j,h in enumerate(hs)]
  for m in names:
   a=1 if m in ('fixed','adam_tuned') else ra if m=='random' or u<.25 else int(np.argmax(v[m]+.02/np.sqrt(1+counts[m])))
   q=qs[m];adam=m=='adam_tuned';p,pm,L,ok=branch(q,mem[m],a,z,ds,hs,adam);c,cm,C,cok=branch(q,mem[m],1,z,ds,hs,adam)
   # Both branches receive identical continuation search and fresh tasks.
   pp,_,PL,_=branch(p,pm,1,zz,fs,hs,adam);cc,_,CL,_=branch(c,cm,1,zz,fs,hs,adam)
   # Use separate reward tasks, never final heldout tasks.
   # Same tasks shared by all methods; generated outside method loop below via deterministic seed.
   rl=[run(d,pp,h) for d,h in zip(rs,hs)];cl=[run(d,cc,h) for d,h in zip(rs,hs)];reward=float(np.clip(1-np.mean(np.array(rl)/np.array(cl)),-.25,.25))
   immediate=float(np.clip(1-np.mean(np.array(L)[1:, :].min(1)/np.array(L)[1:,0]),0,.25)) if ok else 0.
   if m not in ('fixed','random','adam_tuned'):
    counts[m][a]+=1;v[m][a]+=((reward if m=='counterfactual' else immediate)-v[m][a])/counts[m][a]
   qs[m]=p;mem[m]=pm
   hist[m].append(dict(arm=a,accepted=ok,control_accepted=cok,losses=L,control_losses=C,continuation_losses=PL,control_continuation_losses=CL,reward_losses=rl,control_reward_losses=cl,reward=reward,immediate=immediate,values=v[m].tolist(),counts=counts[m].tolist(),optimizer=p.tolist(),policy=pm.tolist()))
 rec={m:[] for m in names};raw=[]
 for k in range(6):
  h=[20,44,76,112][k%4];d=make(367000000+i*100+k,h,2);b=run(d,q0,h,True);r={'ancestor':b}
  for m in names:r[m]=run(d,qs[m],h,True);rec[m].append(100*(1-r[m]/b))
  raw.append(r)
 rec.update(seed=167000+i,initial=q0.tolist(),initial_policy=m0.tolist(),optimizers={m:q.tolist() for m,q in qs.items()},policies={m:q.tolist() for m,q in mem.items()},history=hist,heldout_raw=raw);rows.append(rec)
a={m:np.array([np.mean(r[m]) for r in rows]) for m in names}
def ci(d):
 e=t.ppf(1-.05/(2*4),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));return [float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(means={m:ci(v) for m,v in a.items()},paired={m:ci(a['counterfactual']-a[m]) for m in names if m!='counterfactual'},accepted={m:sum(h['accepted'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v<0 for r in rows for v in r[m]) for m in names},calls=calls,tasks=tasks,updates=calls*S,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res));print({k:v for k,v in res.items() if k!='rows'})