import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,time,resource
from pathlib import Path
from scipy.stats import t
P=Path(__file__);exec(P.with_name('genesis_context.py').read_text().split('rows=[]')[0]);start=time.perf_counter()
# Equal fresh initialization; neural correction initially zero.
def evaluate(d,q,h,test=False):
 p,grad,bs,val,hold=d;p=p.copy();m=np.zeros_like(p);v=m.copy();b1,b2=1-np.exp(q[20:22]);
 for i,b in enumerate(bs,1):
  g=grad(p,b);m=b1*m+(1-b1)*g;v=b2*v+(1-b2)*g*g;u=m/(1-b1**i)/(np.sqrt(v/(1-b2**i))+np.exp(q[22]));f=np.stack([np.tanh(u),np.tanh(g*10),np.tanh(m*10)],1);u+=np.tanh(np.tanh(f@q[1:13].reshape(3,4))@q[13:17]);c=np.array([np.log(h/12),np.clip(np.log(np.sqrt(np.mean(g*g))+1e-8),-8,4),np.clip(np.log(np.sqrt(np.mean(p*p))+1e-8),-8,4)]);p-=np.exp(q[0]+np.clip(q[17:20]@c,-5,3))*u
 x,y=hold if test else val;return float(np.mean((np.tanh(x@p[:8*h].reshape(8,h))@p[8*h:]-y)**2)/max(np.mean(y*y),1e-9))
prior=json.loads(P.with_name('genesis_covariance124.json').read_text())['rows']
names=['reward','covariance','fixed'];rows=[];calls=tasks=0
lo=np.r_[-7,[-2]*16,[-1]*3,-5,-9,-18];hi=np.r_[-2,[2]*16,[1]*3,-.7,-1,-5]
for i in range(12):
 rng=np.random.default_rng(125000+i);q0=np.array(prior[i]['optimizers']['fixed']);qs={m:q0.copy() for m in names};mem={m:np.zeros(23) for m in names};hist={m:[] for m in names};cov={m:np.eye(23) for m in names}
 for k in range(10):
  widths=[12,24,48,64];ds=[task(125000000+i*1000+k*10+j,h,j%3) for j,h in enumerate(widths)];tasks+=4;z=rng.normal(size=(4,23));perm=rng.permutation(23);z[:,1:17]*=2
  for m in names:
   q=qs[m];n=z.copy();bias=mem[m] if m!='fixed' else np.zeros(23)
   if m in ('covariance','reward'):
    n[:2,1:17]/=2; n[:2]=n[:2]@np.linalg.cholesky(cov[m]).T; n[:2,1:17]*=2
   n[:2]+=bias
   pool=np.clip(np.vstack([q,q+.08*n]),lo,hi)
   losses=np.array([[evaluate(d,p,h) for p in pool] for d,h in zip(ds,widths)]);calls+=losses.size;j=int((losses/losses[:,0,None]).mean(0).argmin());qs[m]=pool[j].copy();mem[m]=np.clip(.7*mem[m]+.3*(pool[j]-q)/.08,-2,2);hist[m].append(j)
   if m=='reward':
    scores=-(losses[:,1:]/losses[:,0,None]).mean(0); w=scores-scores.mean(); w=w/max(np.linalg.norm(w),1e-9); zz=n.copy();zz[:,1:17]/=2; zz/=np.maximum(np.linalg.norm(zz,axis=1,keepdims=True),1e-9); mem[m]=np.clip(.7*bias+.3*(w@n),-2,2); c=cov[m]+.15*sum(w[a]*np.outer(zz[a],zz[a])*23 for a in range(4)); ev,V=np.linalg.eigh(c); c=(V*np.clip(ev,.25,4))@V.T;cov[m]=c*23/np.trace(c)
   if m=='covariance' and j:
    v=(pool[j]-q)/.08;v[1:17]/=2;v=v/max(np.linalg.norm(v),1e-9);c=.85*cov[m]+.15*(.5*np.eye(23)+.5*23*np.outer(v,v));cov[m]=c*23/np.trace(c)
 rec={m:[] for m in names}
 for k in range(8):
  h=[20,36,72,96][k%4];d=task(325000000+i*100+k,h,k%3);tasks+=1;b=evaluate(d,q0,h,True);calls+=1
  for m in names:rec[m].append(100*(1-evaluate(d,qs[m],h,True)/b));calls+=1
 rec.update(optimizers={m:q.tolist() for m,q in qs.items()},memory={m:v.tolist() for m,v in mem.items()},history=hist,covariance_matrix={m:c.tolist() for m,c in cov.items()});rows.append(rec)
a={m:np.array([np.mean(r[m]) for r in rows]) for m in names};ci={}
for m in ['fixed','covariance','unchanged']:
 d=a['reward']-a.get(m,0);e=t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12);ci[m]=[float(d.mean()),float(d.mean()-e),float(d.mean()+e)]
res=dict(means={m:float(v.mean()) for m,v in a.items()},harm={m:sum(v<0 for r in rows for v in r[m]) for m in names},accepted={m:sum(j!=0 for r in rows for j in r['history'][m]) for m in names},ci_pp=ci,calls=calls,tasks=tasks,updates=calls*12+tasks*40,seconds=time.perf_counter()-start,peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows);P.with_suffix('.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'})
