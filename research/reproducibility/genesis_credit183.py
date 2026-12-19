from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_protected178.json').read_text())['rows']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
methods=['delayed','frozen','random','direct']
for i,r in enumerate(prior[:16]):
 rng=np.random.default_rng(183000+i); q0,w0=map(np.array,r['checkpoints']['adaptive']); states={m:[q0.copy(),w0.copy()] for m in methods}; hist={m:[] for m in methods}
 for k in range(2):
  perturb=rng.normal(size=4)*.15; noises=rng.normal(size=(2,2,3,23)); picks=rng.integers(4,size=(2,2)); widths=[24,48,32,64,40,56,28,72,36,60]; ds=[task(883000000+i*1000+k*20+j,h,j%2) for j,h in enumerate(widths)];tasks+=10
  for m in methods:
   q,w=states[m]; branches=[]
   for b in range(2):
    ww=np.clip(w+b*perturb if m=='delayed' else w,-2,2); p=q.copy(); trace=[]
    for s in range(2):
     pool=np.clip(np.vstack([p,p+.08*noises[b,s]*scale]),lo,hi); L=np.array([[evaluate(ds[4*s+j],v,widths[4*s+j]) for v in np.vstack([pool,q0])] for j in range(4)]);calls+=20
     g=1-L[:,:4]/L[:,0,None]; X=np.column_stack([np.ones(4),g[:2].mean(0)*10,g[:2].min(0)*10,np.linalg.norm(pool-p,axis=1)]); j=int(picks[b,s] if m=='random' else np.argmax(g[:2].mean(0) if m=='direct' else X@ww)); a=1-L[2:,j]/L[2:,4]; ok=bool(j and g[2:,j].mean()>.005 and g[2:,j].min()>-.01 and a.min()>=-.01 and a.mean()>=0);p=pool[j].copy() if ok else p;trace.append(dict(choice=j,accepted=ok,loss=L.tolist()))
    losses=[evaluate(ds[j],p,widths[j]) for j in (8,9)];calls+=2;branches.append(dict(q=p,w=ww,loss=losses,trace=trace))
   a,b=branches; gain=1-np.array(b['loss'])/a['loss']; choose=int(gain.mean()>.005 and gain.min()>=-.01); selected=branches[choose];states[m]=[selected['q'],selected['w'] if m=='delayed' else w.copy()];hist[m].append(dict(chosen=choose,gain=gain.tolist(),branches=[{**v,'q':v['q'].tolist(),'w':v['w'].tolist()} for v in branches]))
 raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=task(983000000+i*100+k,h,2);tasks+=1;calls+=5;raw.append(dict(ancestor=evaluate(d,q0,h,True),**{m:evaluate(d,states[m][0],h,True) for m in methods}))
 rows.append(dict(seed=183000+i,initial_optimizer=q0.tolist(),initial_weights=w0.tolist(),history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.array(x);e=t.ppf(1-.05/8,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in methods};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['delayed']-a[m]) for m in methods[1:]},controller_accepts=sum(v['chosen'] for r in rows for v in r['history']['delayed']),calls=calls,tasks=tasks,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,allow_nan=False));print({k:v for k,v in res.items() if k!='rows'})
