from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_credit184.json').read_text())['rows']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
methods=['replay','recent','frozen','random']; rates=[0.,.025,.1]; windows=[1,4,8]
for i,r in enumerate(prior):
 rng=np.random.default_rng(185000+i);q0=np.array(r['checkpoints']['learned']);w0=np.array(r['controller']);states={m:q0.copy() for m in methods};weights={m:w0.copy() for m in methods};buffers={m:[] for m in methods};hist=[]
 for k in range(8):
  widths=[24,48,32,64];ds=[task(185000000+i*1000+k*10+j,h,j%2) for j,h in enumerate(widths)];tasks+=4;noise=rng.normal(size=(4,23));pick=int(rng.integers(5));record={}
  for m in methods:
   q=states[m];w=weights[m];pool=np.clip(np.vstack([q,q+.08*noise*scale]),lo,hi);L=np.array([[evaluate(d,p,h) for p in pool] for d,h in zip(ds,widths)]);calls+=20;g=1-L/L[:,0,None];X=np.column_stack([np.ones(5),g[:2].mean(0)*10,g[:2].min(0)*10,np.linalg.norm(pool-q,axis=1)]);j=pick if m=='random' else int(np.argmax(X@w));ok=bool(g[2:,j].mean()>.005 and g[2:,j].min()>-.01);states[m]=pool[j].copy() if ok else q
   # All arms compute the same nine candidate updates; only replay/recent adopt one.
   buf=buffers[m];buf.append((X,g[2]*10)); candidates=[];errors=[];policies=[]
   for window in windows:
    # Fixed 40 rows per candidate, cycling available examples deterministically.
    xx=np.concatenate([a for a,b in buf[-window:]]); yy=np.concatenate([b for a,b in buf[-window:]]);idx=np.arange(40)%len(xx);xx=xx[idx];yy=yy[idx];grad=xx.T@(xx@w-yy)/40
    for rate in rates:
     v=np.clip(w-rate*grad,-2,2);candidates.append(v);errors.append(float(np.mean((X@v-g[3]*10)**2)));policies.append([window,rate])
   eligible=range(9) if m=='replay' else range(3);best=min(eligible,key=lambda a:errors[a]);
   if m in ['replay','recent']:weights[m]=candidates[best]
   record[m]=dict(loss=L.tolist(),features=X.tolist(),choice=int(j),accepted=ok,policy=policies[best],errors=errors,weights=weights[m].tolist())
  hist.append(record)
 raw=[]
 for k in range(12):
  h=[20,44,76,112][k%4];d=task(985000000+i*100+k,h,2);tasks+=1;calls+=5;raw.append(dict(ancestor=evaluate(d,q0,h,True),**{m:evaluate(d,states[m],h,True) for m in methods}))
 rows.append(dict(seed=185000+i,initial_optimizer=q0.tolist(),initial_weights=w0.tolist(),history=hist,heldout=raw,checkpoints={m:states[m].tolist() for m in methods},controllers={m:weights[m].tolist() for m in methods}))
def ci(x):
 x=np.array(x);e=t.ppf(1-.05/8,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in methods};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['replay']-a[m]) for m in methods[1:]},policy_counts={str([w,l]):sum(v['replay']['policy']==[w,l] for r in rows for v in r['history']) for w in windows for l in rates},calls=calls,tasks=tasks,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,allow_nan=False));print({k:v for k,v in res.items() if k!='rows'})
