# Equal-budget sequential controller: spend 96 updates on reference or on candidate.
from pathlib import Path
src=Path(__file__).with_name('genesis_029.py').read_text()
exec(src[:src.index('for seed in range(12):')])
body=src[src.index('for seed in range(12):'):src.index(' F=[];Y=[];')]
# reference is 4 updates per task; candidate gets 12 or 16. All methods share initial 4 updates.
body=body.replace('def batch(pool,shifts,k):','def batch(pool,shifts,k):').replace('out={}','$PLACEHOLDER$')
body=body[:body.index('  $PLACEHOLDER$')]+'''  out={}
  def evaluate(w):
   z=np.einsum('ijk,ik->ij',Q,w);return np.mean((z>0)==v),np.mean(np.logaddexp(0,z)-v*z)
  out['reference']=evaluate(w0)
  for budget in (288,384):
   for method in methods:
    w=w0.copy();n=n0.copy();g=gain.copy();aa=al.copy()
    if method=='uniform':step(w,allix,budget//24-4,n)
    elif method=='initial':step(w,np.argsort(initial)[-12:],(budget-96)//12,n)
    else:
     for _ in range((budget-96)//24):
      ix=np.argsort(np.where(n<28,g if method=='progress' else aa,-np.inf))[-6:];before=loss(w,ix);step(w,ix,4,n);g[ix]=before-loss(w,ix)
      if method=='alignment':aa[ix]=align(w,ix)
    assert n.sum()==budget
    out[method,budget]=evaluate(w)
  return feat,out
'''
extra='''
 for k in (2,8):
  policies=['adaptive','quarter','always','never','absolute']+methods
  S={p:np.zeros((3,4)) for p in policies};N={p:np.zeros((3,4)) for p in policies}
  for j in range(60):
   group=['familiar','unseen','challenge'][(j//5)%3];shifts={'familiar':['clean','noise','mask','dim'],'unseen':['invert','rotate'],'challenge':['shift','permute']}[group]
   f,fb=batch(m,shifts,k);_,audit=batch(e,shifts,k);c=int(np.digitize(f[3],[.35,1.2])); coin=r.random()
   for p in policies:
    n=N[p][c];s=S[p][c];score=s/np.maximum(n,1)+.05*np.sqrt(np.log(n.sum()+2)/np.maximum(n,1));score[n==0]=np.inf
    idx=methods.index(p) if p in methods else int(np.argmax(score));arm=methods[idx]
    compare=p=='always' or (p=='quarter' and coin<.25) or (p=='adaptive' and n[idx]<3)
    # competitive controllers only update on comparison rounds; absolute updates every round.
    if compare or p=='absolute':
     reward=fb['reference'][1]-fb[arm,288][1] if compare else -fb[arm,384][1]
     s[idx]+=reward;n[idx]+=1
    # never is fixed uniform, rather than an untrained bandit.
    if p=='never':arm='uniform'
    acc,loss=audit[arm,384];rows.append((seed,k*2,j,group,p,acc,loss,int(compare),arm))
'''
exec(body.replace('2900+seed','3600+seed').replace('range(12):','range(8):',1)+extra)
D=pd.DataFrame(rows,columns=['seed','examples','step','group','policy','acc','loss','compare','arm']);D.to_csv(Path(__file__).with_name('genesis_036_raw.csv'),index=False)
print(D.groupby('policy')[['acc','loss','compare']].mean());print(D.groupby(['group','policy']).loss.mean().unstack());print(D.groupby(['examples','policy']).acc.mean().unstack());p=D.groupby(['seed','policy']).loss.mean().unstack()
for b in ['quarter','always','absolute','uniform','alignment']:
 d=p.adaptive-p[b];print(b,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,7)*d.std(ddof=1)/np.sqrt(8))
print('rows',len(D),'runtime',time.perf_counter()-start)
