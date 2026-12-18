from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_protected178.json').read_text())['rows']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
methods=['adaptive','frozen','direct','random']
for i,r in enumerate(prior):
 q0,w0=map(np.array,r['checkpoints']['adaptive'])
 for rep in range(2):
  seed=180000+i*2+rep; rng=np.random.default_rng(seed); states={m:[q0.copy(),w0.copy()] for m in methods};hist={m:[] for m in methods}
  for k in range(5):
   noise=rng.normal(size=(3,23));pick=int(rng.integers(4)); widths=[24,48,32,64,36,72];ds=[task(seed*1000+k*10+j,h,j%2) for j,h in enumerate(widths)];tasks+=6
   for m in methods:
    q,w=states[m];pool=np.clip(np.vstack([q,q+.08*noise*scale]),lo,hi);L=np.array([[evaluate(d,p,h) for p in np.vstack([pool,q0])] for d,h in zip(ds,widths)]);calls+=L.size
    g=1-L[:,:4]/L[:,0,None];X=np.column_stack([np.ones(4),g[:2].mean(0)*10,g[:2].min(0)*10,np.linalg.norm(pool-q,axis=1)])
    j=pick if m=='random' else int(np.argmax(g[:2].mean(0) if m=='direct' else X@w));a=1-L[2:4,j]/L[2:4,4];accepted=bool(j and g[2:4,j].mean()>.005 and g[2:4,j].min()>-.01 and a.min()>=-.01 and a.mean()>=0)
    nw=np.clip(w+.05*X.T@(g[2:4].mean(0)-X@w)/4,-2,2); old=int(np.argmax(X@w));new=int(np.argmax(X@nw));gate=bool(new!=old and (g[4:,new]-g[4:,old]).mean()>.005 and (g[4:,new]-g[4:,old]).min()>=-.01)
    states[m]=[pool[j] if accepted else q,nw if m=='adaptive' and gate else w];hist[m].append(dict(choice=j,accepted=accepted,controller_gate=gate,pool=pool.tolist(),loss=L.tolist(),features=X.tolist(),proposed_weights=nw.tolist()))
  raw=[]
  for k in range(12):
   h=[28,52,84,120][k%4];d=task(seed*1000+500+k,h,2);tasks+=1;calls+=5;raw.append(dict(ancestor=evaluate(d,q0,h,True),**{m:evaluate(d,states[m][0],h,True) for m in methods}))
  rows.append(dict(seed=seed,lineage=i,initial_optimizer=q0.tolist(),initial_weights=w0.tolist(),history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.array(x);e=t.ppf(1-.05/8,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for r in rows if r['lineage']==i for v in r['heldout']]) for i in range(len(prior))]) for m in methods}
res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['adaptive']-a[m]) for m in methods[1:]},accepted={m:sum(v['accepted'] for r in rows for v in r['history'][m]) for m in methods},controller_accepted=sum(v['controller_gate'] for r in rows for v in r['history']['adaptive']),calls=calls,tasks=tasks,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,allow_nan=False));print({k:v for k,v in res.items() if k!='rows'})
