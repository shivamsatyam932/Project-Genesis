import os,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
start=time.perf_counter()
src=Path(__file__).with_name('genesis_029.py').read_text()
exec(src[:src.index('for seed in range(12):')].replace('start=time.perf_counter(); ',''))
body=src[src.index('for seed in range(12):'):src.index(' F=[];Y=[];')]
extra='''
 for k in (2,8):
  for schedule in ('return','mixed'):
   rng=np.random.default_rng(31000+seed*100+k)
   groups=['familiar','unseen','challenge','familiar','unseen','challenge']
   seq=np.repeat(groups,6) if schedule=='return' else np.tile(groups,6)
   policies=methods+['random','ucb','discounted','context','shuffled_context']
   sums={p:np.zeros((3,4)) for p in policies}; counts={p:np.zeros((3,4)) for p in policies}
   for j,group in enumerate(seq):
    shifts={'familiar':['clean','noise','mask','dim'],'unseen':['invert','rotate'],'challenge':['shift','permute']}[group]
    f,feedback=batch(m,shifts,k); _,audit=batch(e,shifts,k)
    # Fixed context bins from median initial loss, no environment labels.
    context=int(np.digitize(f[3],[.35,1.2])); shuffled=int(rng.integers(3))
    for p in policies:
     ts=time.perf_counter(); c=context if p=='context' else shuffled if p=='shuffled_context' else 0
     if p in methods: idx=methods.index(p)
     elif p=='random': idx=int(rng.integers(4))
     else:
      if p=='discounted': sums[p]*=.85; counts[p]*=.85
      n=counts[p][c]; s=sums[p][c]; idx=int(np.argmax(s/np.maximum(n,1e-9)+.25*np.sqrt(np.log(n.sum()+2)/np.maximum(n,1e-9))))
     arm=methods[idx]; sums[p][c,idx]-=feedback[arm][1]; counts[p][c,idx]+=1
     overhead=time.perf_counter()-ts
     acc,loss,dt=audit[arm]; rows.append((seed,k*2,schedule,j,group,context,p,arm,acc,loss,loss-min(v[1] for v in audit.values()),dt+feedback[arm][2]+overhead))
'''
exec(body.replace('2900+seed','3100+seed').replace('range(12):','range(8):',1)+extra)
D=pd.DataFrame(rows,columns=['seed','examples','schedule','step','group','context','policy','arm','acc','loss','regret','seconds']);D.to_csv(Path(__file__).with_name('genesis_031_raw.csv'),index=False)
for keys in [['policy'],['schedule','policy'],['group','policy'],['examples','policy']]:print(D.groupby(keys)[['acc','loss','regret','seconds']].mean().round(5).to_string())
print('context counts',pd.crosstab(D[D.policy=='context'].group,D[D.policy=='context'].context));print('return phases',D[D.schedule=='return'].assign(phase=lambda x:x.step//18).groupby(['phase','policy']).loss.mean().unstack().round(5).to_string())
p=D.groupby(['seed','policy']).loss.mean().unstack()
for b in ['ucb','discounted','shuffled_context','alignment','uniform']:
 d=p.context-p[b];print('context minus',b,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,7)*d.std(ddof=1)/np.sqrt(8))
print('rows',len(D),'runtime',time.perf_counter()-start)
