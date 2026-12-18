from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_offline177.json').read_text())['rows']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
methods=['adaptive','frozen','random'];
def problem(q,noise,seed):
 global calls,tasks
 pool=np.clip(np.vstack([q,q+.08*noise*scale]),lo,hi); L=[]
 for j,h in enumerate([24,48,32,64]):
  d=task(seed+j,h,j%2);tasks+=1;L.append([evaluate(d,p,h) for p in pool]);calls+=4
 L=np.array(L);g=1-L/L[:,0,None];X=np.column_stack([np.ones(4),g[:2].mean(0)*10,g[:2].min(0)*10,np.linalg.norm(pool-q,axis=1)]);return pool,X,g[2:]
for i,r in enumerate(prior):
 rng=np.random.default_rng(178000+i);q0=np.array(r['checkpoints']['offline_online'][0]);w0=np.array(r['initial_weights']);states={m:[q0.copy(),w0.copy()] for m in methods};hist={m:[] for m in methods}
 for k in range(5):
  noise=rng.normal(size=(3,23));pick=int(rng.integers(4));seed=478000000+i*10000+k*10
  for m in methods:
   q,w=states[m];pool,X,g=problem(q,noise,seed);j=pick if m=='random' else int(np.argmax(X@w));accepted=bool(j and g[:,j].mean()>.005 and g[:,j].min()>-.01);neww=np.clip(w+.05*X.T@(g.mean(0)-X@w)/4,-2,2);states[m]=[pool[j] if accepted else q,neww if m=='adaptive' else w];hist[m].append(dict(choice=j,accepted=accepted,pool=pool.tolist(),features=X.tolist(),gate=g.tolist(),proposed_weights=neww.tolist()))
 raw=[]
 for k in range(12):
  h=[20,44,76,112][k%4];domain=k%3;d=task(578000000+i*100+k,h,domain);tasks+=1;calls+=4;raw.append(dict(domain=domain,ancestor=evaluate(d,q0,h,True),**{m:evaluate(d,states[m][0],h,True) for m in methods}))
 rows.append(dict(seed=178000+i,initial_optimizer=q0.tolist(),initial_weights=w0.tolist(),history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.array(x);e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in methods};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['adaptive']-a[m]) for m in methods[1:]},accepted={m:sum(v['accepted'] for r in rows for v in r['history'][m]) for m in methods},calls=calls,tasks=tasks,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,allow_nan=False));print({k:v for k,v in res.items() if k!='rows'})
