from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_generalization176.json').read_text())['rows']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
def problem(q,rng,seed):
 global calls,tasks
 pool=np.clip(np.vstack([q,q+.08*rng.normal(size=(3,23))*scale]),lo,hi)
 L=[]
 for j,h in enumerate([24,48,64]):
  d=task(seed+j,h,j%2);tasks+=1;L.append([evaluate(d,p,h) for p in pool]);calls+=4
 L=np.array(L);g=1-L/L[:,0,None];X=np.column_stack([np.ones(4),g[:2].mean(0)*10,g[:2].min(0)*10,np.linalg.norm(pool-q,axis=1)]);return pool,X,g[2]
methods=['offline_online','offline_frozen','random_init_online','random_search']
for i,r in enumerate(prior):
 rng=np.random.default_rng(177000+i);q0=np.array(r['checkpoints']['population'][0]); Xs=[];ys=[];offline=[]
 for k in range(20):
  pool,X,y=problem(q0,rng,177000000+i*10000+k*10);Xs.extend(X);ys.extend(y);offline.append(dict(X=X.tolist(),y=y.tolist()))
 X=np.array(Xs);y=np.array(ys);w=np.linalg.solve(X.T@X+.1*np.eye(4),X.T@y);initial=w.copy();states={m:[q0.copy(),w.copy() if m.startswith('offline') else rng.normal(0,.1,4)] for m in methods};hist={m:[] for m in methods}
 for k in range(5):
  seed=178000000+i*10000+k*10;noise_seed=int(rng.integers(2**31));pick=int(rng.integers(4))
  for m in methods:
   q,w=states[m];pool,X,y=problem(q,np.random.default_rng(noise_seed),seed);j=pick if m=='random_search' else int(np.argmax(X@w));neww=np.clip(w+.05*X.T@(y-X@w)/4,-2,2) if m.endswith('online') else w;states[m]=[pool[j],neww];hist[m].append(dict(X=X.tolist(),y=y.tolist(),pool=pool.tolist(),choice=j,weights=neww.tolist()))
 raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=task(377000000+i*100+k,h,2);tasks+=1;calls+=5;raw.append(dict(ancestor=evaluate(d,q0,h,True),**{m:evaluate(d,states[m][0],h,True) for m in methods}))
 rows.append(dict(seed=177000+i,offline=offline,initial_weights=initial.tolist(),history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.array(x);e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in methods};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a[methods[0]]-a[m]) for m in methods[1:]},calls=calls,tasks=tasks,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res));print({k:v for k,v in res.items() if k!='rows'})
