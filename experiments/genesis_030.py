import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from pathlib import Path
from scipy.stats import t
start=time.perf_counter()
# Reuse GEN-029 task generator and candidate strategies, without its controller.
src=Path(__file__).with_name('genesis_029.py').read_text()
# Execute only definitions and seed-local batch generator; no prior experiment loop.
prefix=src[:src.index('for seed in range(12):')]
body=src[src.index('for seed in range(12):'):src.index(' F=[];Y=[];')]
exec(prefix.replace('start=time.perf_counter(); ',''))
rows=[]
# Separate feedback and audit batches; only chosen arm feedback is revealed.
extra='''
 for k in (2,4,8):
  for schedule in ('blocked','interleaved'):
   rng=np.random.default_rng(80000+seed*100+k)
   groups=['familiar','unseen','challenge','familiar']
   seq=np.repeat(groups,12) if schedule=='blocked' else np.tile(groups,12)
   arms=methods; policies=arms+['random','ucb','discounted']
   sums={p:np.zeros(4) for p in policies}; counts={p:np.zeros(4) for p in policies}
   for j,group in enumerate(seq):
    shifts={'familiar':['clean','noise','mask','dim'],'unseen':['invert','rotate'],'challenge':['shift','permute']}[group]
    _,feedback=batch(m,shifts,k); _,audit=batch(e,shifts,k)
    for p in policies:
     ts=time.perf_counter()
     if p in arms: aidx=arms.index(p)
     elif p=='random': aidx=rng.integers(4)
     else:
      if p=='discounted': sums[p]*=.85; counts[p]*=.85
      score=sums[p]/np.maximum(counts[p],1e-9)+.25*np.sqrt(np.log(j+2)/np.maximum(counts[p],1e-9))
      aidx=int(np.argmax(score))
     arm=arms[aidx]; reward=-feedback[arm][1]; sums[p][aidx]+=reward; counts[p][aidx]+=1
     overhead=time.perf_counter()-ts
     acc,loss,dt=audit[arm]; regret=loss-min(v[1] for v in audit.values())
     rows.append((seed,k*2,schedule,j,group,p,arm,acc,loss,regret,dt+feedback[arm][2]+overhead))
'''
# Fresh seeds, same frozen feature architecture.
exec(body.replace('2900+seed','3000+seed').replace('range(12):','range(6):',1)+extra.replace('groups,12','groups,4'))
D=pd.DataFrame(rows,columns=['seed','examples','schedule','step','group','policy','arm','acc','loss','regret','seconds']); D.to_csv(Path(__file__).with_name('genesis_030_raw.csv'),index=False)
for keys in [['policy'],['schedule','policy'],['group','policy'],['examples','policy']]: print(D.groupby(keys)[['acc','loss','regret','seconds']].mean().round(5).to_string())
print('blocked phases',D[D.schedule=='blocked'].assign(phase=lambda x:x.step//4).groupby(['phase','policy']).loss.mean().unstack().round(4).to_string())
p=D.groupby(['seed','policy']).loss.mean().unstack(); d=p.discounted-p.ucb; print('discounted minus ucb',d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,5)*d.std(ddof=1)/np.sqrt(6));print('rows',len(D),'runtime',time.perf_counter()-start)
