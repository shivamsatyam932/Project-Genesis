import os,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
start=time.perf_counter()
src=Path(__file__).with_name('genesis_029.py').read_text()
exec(src[:src.index('for seed in range(12):')].replace('start=time.perf_counter(); ',''))
body=src[src.index('for seed in range(12):'):src.index(' F=[];Y=[];')]
body=body.replace('return feat,out','z0=np.einsum("ijk,ik->ij",Q,W); reference=np.mean(np.logaddexp(0,z0)-v*z0); return feat,out,reference')
extra='''
 for k in (2,8):
  for schedule in ('natural','offset'):
   rng=np.random.default_rng(34000+seed*100+k)
   seq=np.repeat(['familiar','unseen','challenge']*3,4)
   policies=methods+['local_raw','shared_raw','local_gain','shared_gain','shuffled_gain']
   sums={p:np.zeros((3,4)) for p in policies}; counts={p:np.zeros((3,4)) for p in policies}
   for j,group in enumerate(seq):
    shifts={'familiar':['clean','noise','mask','dim'],'unseen':['invert','rotate'],'challenge':['shift','permute']}[group]
    f,feedback,ref=batch(m,shifts,k); _,audit,_=batch(e,shifts,k)
    c=int(np.digitize(f[3],[.35,1.2])); shuffled=int(rng.integers(3))
    offset={'familiar':0.,'unseen':1.,'challenge':.5}[group] if schedule=='offset' else 0.
    for p in policies:
     ts=time.perf_counter(); cc=shuffled if p=='shuffled_gain' else c
     n=counts[p][cc]; s=sums[p][cc]; other=counts[p].sum(0)-n; prior=np.divide(sums[p].sum(0)-s,other,out=np.zeros(4),where=other>0)
     strength=np.minimum(other,4) if p.startswith('shared') or p=='shuffled_gain' else np.zeros(4)
     eff=n+strength
     if p in methods: idx=methods.index(p)
     else: idx=int(np.argmax((s+strength*prior)/np.maximum(eff,1e-9)+.25*np.sqrt(np.log(n.sum()+2)/np.maximum(eff,1e-9))))
     arm=methods[idx]; reward=-(feedback[arm][1]+offset)
     if p.endswith('gain'): reward+=ref+offset
     sums[p][cc,idx]+=reward; counts[p][cc,idx]+=1
     overhead=time.perf_counter()-ts; acc,loss,dt=audit[arm]; rows.append((seed,k*2,schedule,j,group,p,arm,acc,loss,dt+feedback[arm][2]+overhead,float(strength[idx])))
'''
exec(body.replace('2900+seed','3400+seed').replace('range(12):','range(8):',1)+extra)
D=pd.DataFrame(rows,columns=['seed','examples','schedule','step','group','policy','arm','acc','loss','seconds','prior_strength']);D.to_csv(Path(__file__).with_name('genesis_034_raw.csv'),index=False)
for keys in [['policy'],['schedule','policy'],['group','policy'],['examples','policy']]:print(D.groupby(keys)[['acc','loss','seconds','prior_strength']].mean().round(6).to_string())
p=D.groupby(['seed','policy']).loss.mean().unstack()
for b in ['local_raw','shared_raw','local_gain','shuffled_gain','alignment','uniform']:
 d=p.shared_gain-p[b];print('shared_gain minus',b,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,7)*d.std(ddof=1)/np.sqrt(8))
print('rows',len(D),'runtime',time.perf_counter()-start)
