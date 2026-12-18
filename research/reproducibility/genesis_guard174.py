from pathlib import Path
P=Path(__file__)
exec(P.with_name('genesis_reward125.py').read_text().split('prior=json.loads')[0])
start=time.perf_counter(); prior=json.loads(P.with_name('genesis_horizon173.json').read_text())['rows']; names=['guarded','online','frozen','random']; rows=[]; calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5];scale=np.r_[1,[2]*16,[1]*6]
def make(seed,h,j):
 global tasks
 tasks+=1;return task(seed,h,j%3)
def ev(d,q,h,test=False):
 global calls
 calls+=1;return evaluate(d,q,h,test)
def features(L,n):
 R=L/L[:,0,None];g=1-R.mean(0);worst=1-R.max(0);return g,worst,np.clip(np.column_stack([np.ones(4),g*10,worst*10,np.r_[0,np.linalg.norm(n,axis=1)/5]]),-5,5)
for i,r in enumerate(prior):
 rng=np.random.default_rng(174000+i);q0,mem0,w0=map(np.array,r['checkpoints']['frozen']);states={m:[q0.copy(),mem0.copy(),w0.copy()] for m in names};hist={m:[] for m in names}
 for k in range(5):
  hs=[24,48,32,64,80,40,56,72];ds=[make(174000000+i*10000+k*100+j,h,j) for j,h in enumerate(hs)];z=rng.normal(size=(3,23));z2=rng.normal(size=(3,23));pick=rng.random(4)
  for m in names:
   q,mem,w=states[m];n=z.copy();n[:2]+=mem;pool=np.clip(np.vstack([q,q+.08*n*scale]),lo,hi)
   L=np.array([[ev(d,x,h) for x in pool] for d,h in zip(ds[:3],hs[:3])]);A=np.array([ev(d,q0,h) for d,h in zip(ds[:3],hs[:3])]);g,worst,X=features(L,n);ok=(g>.005)&(worst>=-.02)&((L/A[:,None]).mean(0)<=1);ok[0]=True
   V=np.array([[ev(d,x,h) for x in pool] for d,h in zip(ds[3:5],hs[3:5])]);target=np.clip(10*(1-(V/V[:,0,None]).mean(0)),-2,2);proposal=np.clip(w+.04*X.T@(target-X@w)/4,-1,1)
   # Independent simulated decision problem: compare old and proposed controller on identical candidates.
   pool2=np.clip(np.vstack([q,q+.08*z2*scale]),lo,hi);B=np.array([[ev(d,x,h) for x in pool2] for d,h in zip(ds[5:7],hs[5:7])]);BA=np.array([ev(d,q0,h) for d,h in zip(ds[5:7],hs[5:7])]);g2,r2,X2=features(B,z2);ok2=(g2>.005)&(r2>=-.02)&((B/BA[:,None]).mean(0)<=1);ok2[0]=True
   old,new=[int(np.argmax(np.where(ok2,g2+X2@v,-np.inf))) for v in (w,proposal)];C=np.array([ev(ds[7],x,hs[7]) for x in pool2]);accept=bool(C[new]<.995*C[old]);wnew=proposal if m=='online' or (m=='guarded' and accept) else w
   j=int(np.argmax(np.where(ok,pick if m=='random' else g+X@wnew,-np.inf)));mem=np.clip(.7*mem+.3*(pool[j]-q)/.08,-1,1);states[m]=[pool[j],mem,wnew];hist[m].append(dict(loss=L.tolist(),ancestral=A.tolist(),training=V.tolist(),gate_features=B.tolist(),gate_ancestor=BA.tolist(),gate_test=C.tolist(),old=old,new=new,gate_accept=accept,choice=j,weights=wnew.tolist()))
 raw=[]
 for k in range(8):
  h=[20,44,76,112][k%4];d=make(374000000+i*100+k,h,k);raw.append(dict(ancestor=ev(d,q0,h,True),**{m:ev(d,states[m][0],h,True) for m in names}))
 rows.append(dict(seed=174000+i,history=hist,heldout=raw,checkpoints={m:[x.tolist() for x in s] for m,s in states.items()}))
def ci(x):
 x=np.asarray(x);e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-e),float(x.mean()+e)]
a={m:np.array([np.mean([100*(1-v[m]/v['ancestor']) for v in r['heldout']]) for r in rows]) for m in names};res=dict(means={m:ci(x) for m,x in a.items()},paired={m:ci(a['guarded']-a[m]) for m in names[1:]},changed={m:sum(h['choice']!=0 for r in rows for h in r['history'][m]) for m in names},gate_accept={m:sum(h['gate_accept'] for r in rows for h in r['history'][m]) for m in names},harm={m:sum(v[m]>v['ancestor'] for r in rows for v in r['heldout']) for m in names},calls=calls,tasks=tasks,updates=calls*12,pretraining_updates=tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,separators=(',',':')));print({k:v for k,v in res.items() if k!='rows'})
