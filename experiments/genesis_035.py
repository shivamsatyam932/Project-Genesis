from pathlib import Path
import time
src=Path(__file__).with_name('genesis_029.py').read_text()
exec(src[:src.index('for seed in range(12):')])
body=src[src.index('for seed in range(12):'):src.index(' F=[];Y=[];')]
extra='''
 for k in (2,8):
  policies=methods+['paired','unpaired','absolute','paired_local']
  sums={p:np.zeros((3,4)) for p in policies}; counts={p:np.zeros((3,4)) for p in policies}
  for j in range(48):
   group=['familiar','unseen','challenge'][(j//4)%3]
   shifts={'familiar':['clean','noise','mask','dim'],'unseen':['invert','rotate'],'challenge':['shift','permute']}[group]
   f,fb=batch(m,shifts,k); _,ref=batch(m,shifts,k); _,audit=batch(e,shifts,k)
   c=int(np.digitize(f[3],[.35,1.2]))
   for p in policies:
    ts=time.perf_counter(); n=counts[p][c]; s=sums[p][c]; other=counts[p].sum(0)-n; prior=np.divide(sums[p].sum(0)-s,other,out=np.zeros(4),where=other>0); strength=np.minimum(other,4) if p!='paired_local' else np.zeros(4); eff=n+strength
    if p in methods: idx=methods.index(p)
    else: idx=int(np.argmax((s+strength*prior)/np.maximum(eff,1e-9)+.1*np.sqrt(np.log(n.sum()+2)/np.maximum(eff,1e-9))))
    arm=methods[idx]; reference=ref if p=='unpaired' else fb
    reward=-fb[arm][1] if p=='absolute' else reference['uniform'][1]-fb[arm][1]
    sums[p][c,idx]+=reward; counts[p][c,idx]+=1
    overhead=time.perf_counter()-ts; acc,loss,dt=audit[arm]
    rows.append((seed,k*2,j,group,p,arm,acc,loss,dt+fb[arm][2]+reference['uniform'][2]+overhead,reward))
'''
exec(body.replace('2900+seed','3500+seed').replace('range(12):','range(8):',1)+extra)
D=pd.DataFrame(rows,columns=['seed','examples','step','group','policy','arm','acc','loss','seconds','reward']); D.to_csv(Path(__file__).with_name('genesis_035_raw.csv'),index=False)
for keys in [['policy'],['group','policy'],['examples','policy'],['policy']]: print(D.groupby(keys)[['acc','loss','seconds']].mean().round(6).to_string())
p=D.groupby(['seed','policy']).loss.mean().unstack()
for b in ['unpaired','absolute','paired_local','alignment','uniform','progress']:
 d=p.paired-p[b];print('paired minus',b,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,7)*d.std(ddof=1)/np.sqrt(8))
print('reward sd',D.groupby('policy').reward.std());print('rows',len(D),'runtime',time.perf_counter()-start)
