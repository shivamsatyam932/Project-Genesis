import numpy as np,time
# Prior knowledge: three candidate predictors with known likelihood model.
# Learn which acquisition rule to use from synthetic development episodes.
A=np.array([[.9,.1,.5],[.1,.9,.5],[.8,.8,.2],[.2,.2,.8],[.65,.35,.5],[.35,.65,.5]])
# utility decisions: identify binary property of latent hypothesis
U=np.array([[1,0,0],[0,1,1]])
def episode(rng,prior,noise,budget=3):
 h=rng.choice(3,p=prior); P=A*(1-2*noise)+noise; obs=rng.random(6)<P[:,h]; return P,obs,h

def run(prior,P,obs,h,alpha):
 p=prior.copy(); used=[]; scores=[]
 for t in range(3):
  q=P@p; post1=P*p/q[:,None]; post0=(1-P)*p/(1-q[:,None]);
  ent=lambda x: -(x*np.log(np.maximum(x,1e-15))).sum(axis=-1)
  ig=ent(p)-q*ent(post1)-(1-q)*ent(post0)
  dv=q*np.max(post1@U.T,axis=1)+(1-q)*np.max(post0@U.T,axis=1)-np.max(U@p)
  s=alpha*ig/np.log(3)+(1-alpha)*dv; s[used]=-np.inf; j=np.argmax(s); used.append(j); p=post1[j] if obs[j] else post0[j]; scores.append(int(np.argmax(U@p)==(h!=0)))
 return scores

def batch(seed,n,shift=False):
 rng=np.random.default_rng(seed); rows=[]
 for i in range(n):
  prior=rng.dirichlet([2,2,2] if not shift else [.6,.6,.6]); noise=rng.uniform(0,.18) if not shift else rng.uniform(.18,.35); P,o,h=episode(rng,prior,noise); rows.append((prior,noise,np.array([run(prior,P,o,h,a) for a in [0,.5,1]])))
 return rows

def features(p,n): return int(p[0]>.5)*4+int(abs(p[1]-p[2])>.25)*2+int(n>.12)
start=time.perf_counter(); allres=[]
for seed in range(8):
 dev=batch(seed,300); sums=np.zeros((8,3)); counts=np.zeros(8)
 for p,n,r in dev:
  k=features(p,n); sums[k]+=r[:,-1]; counts[k]+=1
 fixed=np.argmax(sums.sum(0)); policy=np.argmax(sums+20*(sums.sum(0)/len(dev)),axis=1)
 for shift in [False,True]:
  test=batch(1000+seed+100*shift,300,shift); out=[]
  for p,n,r in test: out.append(np.vstack([r,r[fixed],r[policy[features(p,n)]]]))
  allres.append((seed,shift,np.mean(out,axis=0)))
for shift in [False,True]:
 a=np.array([r for s,z,r in allres if z==shift]); print('shift',shift,'mean',a.mean(0),'paired controller minus fixed', (a[:,4,-1]-a[:,3,-1]).mean(), 'seed differences',a[:,4,-1]-a[:,3,-1])
print('seconds',time.perf_counter()-start)
