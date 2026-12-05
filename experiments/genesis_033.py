import os,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
start=time.perf_counter()
src=Path(__file__).with_name('genesis_029.py').read_text()
exec(src[:src.index('for seed in range(12):')].replace('start=time.perf_counter(); ',''))
body=src[src.index('for seed in range(12):'):src.index(' F=[];Y=[];')]
extra='''
 for k in (2,8):
  for schedule in ('return','aliased'):
   rng=np.random.default_rng(33000+seed*100+k)
   seq=np.repeat(['familiar','unseen','challenge']*2,4)
   policies=methods+['global','local','shared','shared_shuffled','gated','random_gate']
   sums={p:np.zeros((3,4)) for p in policies}; counts={p:np.zeros((3,4)) for p in policies}
   for j,group in enumerate(seq):
    shifts={'familiar':['clean','noise','mask','dim'],'unseen':['invert','rotate'],'challenge':['shift','permute']}[group]
    f,feedback=batch(m,shifts,k); _,audit=batch(e,shifts,k)
    c0=int(np.digitize(f[3],[.35,1.2])); c0=c0 if schedule=='return' else min(c0,1)
    shuffled=int(rng.integers(3))
    for p in policies:
     ts=time.perf_counter(); c=0 if p=='global' else shuffled if p=='shared_shuffled' else c0
     n=counts[p][c]; s=sums[p][c]; gn=counts[p].sum(0); gs=sums[p].sum(0)
     if p in methods: idx=methods.index(p)
     elif p.startswith('shared') or p in ('gated','random_gate'):
      # Exclude current context from prior to avoid counting observations twice.
      other=gn-n; prior=np.divide(gs-s,other,out=np.zeros(4),where=other>0); strength=np.minimum(other,4)
      if p in ('gated','random_gate'):
       # Compare centered arm rewards, only where both contexts have observations.
       overlap=(n>0)&(other>0)
       if overlap.sum()>=2:
        delta=(s[overlap]/n[overlap])-prior[overlap]; mismatch=np.std(delta)
        gate=float(np.exp(-mismatch/.05))
       else: gate=0.
       if p=='random_gate': gate=float(rng.random()<.5)
       strength=strength*gate
      eff=n+strength; idx=int(np.argmax((s+strength*prior)/np.maximum(eff,1e-9)+.25*np.sqrt(np.log(n.sum()+2)/np.maximum(eff,1e-9))))
     else: idx=int(np.argmax(s/np.maximum(n,1e-9)+.25*np.sqrt(np.log(n.sum()+2)/np.maximum(n,1e-9))))
     arm=methods[idx]; sums[p][c,idx]-=feedback[arm][1]; counts[p][c,idx]+=1
     overhead=time.perf_counter()-ts; acc,loss,dt=audit[arm]; rows.append((seed,k*2,schedule,j,group,p,arm,acc,loss,dt+feedback[arm][2]+overhead))
'''
exec(body.replace('2900+seed','3300+seed').replace('range(12):','range(8):',1)+extra)
D=pd.DataFrame(rows,columns=['seed','examples','schedule','step','group','policy','arm','acc','loss','seconds']);D.to_csv(Path(__file__).with_name('genesis_033_raw.csv'),index=False)
for keys in [['policy'],['schedule','policy'],['group','policy'],['examples','policy']]:print(D.groupby(keys)[['acc','loss','seconds']].mean().round(6).to_string())
p=D.groupby(['seed','policy']).loss.mean().unstack()
for b in ['global','local','shared','random_gate','alignment','uniform']:
 d=p.gated-p[b];print('gated minus',b,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,7)*d.std(ddof=1)/np.sqrt(8))
print('rows',len(D),'runtime',time.perf_counter()-start)
