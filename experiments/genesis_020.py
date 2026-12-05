import numpy as np,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
X,y=load_digits(return_X_y=True); X=X/16
# frozen pretrained representation; disjoint source, meta and test images
rows=[]; start=time.perf_counter()
for seed in range(8):
 r=np.random.default_rng(seed); a,b=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=seed); m,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=seed)
 net=MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=seed,early_stopping=True).fit(X[a],y[a]);
 def task(pool,shift):
  c=r.choice(10,2,replace=False); ids=[r.choice(pool[y[pool]==k],24,replace=False) for k in c]; ix=np.concatenate(ids); z=X[ix].copy();
  if shift=='noise': z=np.clip(z+r.normal(0,.25,z.shape),0,1)
  if shift=='mask': z[:,r.choice(64,16,replace=False)]=0
  h=np.maximum(0,z@net.coefs_[0]+net.intercepts_[0]); h=np.c_[h,np.ones(48)]; lab=np.repeat([0,1],24); sup=np.r_[0:4,24:28]; q=np.r_[4:24,28:48];
  # warm start from source classifier difference
  w=np.r_[net.coefs_[1][:,c[1]]-net.coefs_[1][:,c[0]],net.intercepts_[1][c[1]]-net.intercepts_[1][c[0]]];
  return h[sup],lab[sup],h[q],lab[q],w
 def run(d,lr):
  h,l,q,v,w=d; w=w.copy(); vals=[]
  for i in range(12):
   p=1/(1+np.exp(-np.clip(h@w,-40,40))); w-=lr*(h.T@(p-l)/len(l)+.01*w)
   if i in (2,5,11): vals.append(np.mean((q@w>0)==v))
  return np.array(vals)
 rates=[.003,.01,.03,.1,.3,1.]; meta=[task(m,'clean') for _ in range(60)]; tick=time.perf_counter(); scores=np.array([[run(d,k)[-1] for k in rates] for d in meta]); train=time.perf_counter()-tick
 chosen=[rates[np.argmax(scores[:n].mean(0))] for n in (15,60)]
 for shift in ('clean','noise','mask'):
  ds=[task(t,shift) for _ in range(40)]
  for name,lr in [('fixed',.1),('small',.01),('large',.3),('meta15',chosen[0]),('meta60',chosen[1])]:
   tick=time.perf_counter(); acc=np.mean([run(d,lr) for d in ds],0); elapsed=time.perf_counter()-tick; rows.append((seed,shift,name,*acc,elapsed/40))
 print('seed',seed,'rates',chosen,'meta seconds',train,flush=True)
for shift in ('clean','noise','mask'):
 for name in ('fixed','small','large','meta15','meta60'):
  v=np.array([x[3:] for x in rows if x[1:3]==(shift,name)]);print(shift,name,np.round(v.mean(0),6))
for name in ('fixed','small','large'):
 d=np.array([np.mean([x[5] for x in rows if x[0]==s and x[2]=='meta60'])-np.mean([x[5] for x in rows if x[0]==s and x[2]==name]) for s in range(8)]);print('paired meta60 minus',name,d.mean(),d.std(ddof=1)/np.sqrt(8))
print('runtime',time.perf_counter()-start)
