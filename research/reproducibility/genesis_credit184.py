from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_credit183.json').read_text())['rows']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
methods=['learned','frozen','random','direct']; rates=[0.,.05,.2]
for i,r in enumerate(prior):
 rng=np.random.default_rng(184000+i);q0,w0=map(np.array,r['checkpoints']['delayed']);states={m:q0.copy() for m in methods};w=w0.copy();hist=[];rate=.05
 for k in range(6):
  widths=[24,48,32,64];ds=[task(184000000+i*1000+k*10+j,h,j%2) for j,h in enumerate(widths)];tasks+=4;noise=rng.normal(size=(4,23));pick=int(rng.integers(5));record={}
  for m in methods:
   q=states[m];pool=np.clip(np.vstack([q,q+.08*noise*scale]),lo,hi);L=np.array([[evaluate(d,p,h) for p in pool] for d,h in zip(ds,widths)]);calls+=20;g=1-L/L[:,0,None];X=np.column_stack([np.ones(5),g[:2].mean(0)*10,g[:2].min(0)*10,np.linalg.norm(pool-q,axis=1)]);y=g[2:].mean(0)*10
   j=int(pick if m=='random' else np.argmax(g[:2].mean(0) if m=='direct' else X@(w if m=='learned' else w0)));ok=bool(g[2:,j].mean()>.005 and g[2:,j].min()>-.01);states[m]=pool[j].copy() if ok else q
   record[m]=dict(loss=L.tolist(),choice=j,accepted=ok)
   if m=='learned':
    # Fit on one feedback task, select bounded controller learning rate on another.
    grad=X.T@(X@w-g[2]*10)/len(X); candidates=[np.clip(w-a*grad,-2,2) for a in rates]; errors=[float(np.mean((X@v-g[3]*10)**2)) for v in candidates];idx=int(np.argmin(errors));w=candidates[idx];rate=rates[idx];record[m].update(weights=w.tolist(),rate=rate,errors=errors)
  hist.append(record)
 raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=task(984000000+i*100+k,h,2);tasks+=1;calls+=5;raw.append(dict(ancestor=evaluate(d,q0,h,True),**{m:evaluate(d,states[m],h,True) for m in methods}))
 rows.append(dict(seed=184000+i,initial_optimizer=q0.tolist(),initial_weights=w0.tolist(),history=hist,heldout=raw,checkpoints={m:states[m].tolist() for m in methods},controller=w.tolist()))
def ci(x):
 x=np.array(x);e=t.ppf(1-.05/8,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in methods};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['learned']-a[m]) for m in methods[1:]},rate_counts={str(a):sum(v['learned']['rate']==a for r in rows for v in r['history']) for a in rates},calls=calls,tasks=tasks,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,allow_nan=False));print({k:v for k,v in res.items() if k!='rows'})
