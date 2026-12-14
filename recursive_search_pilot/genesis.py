"""Genesis recursive optimizer. Python 3.10+. Run python genesis.py"""
import random, math, json, statistics as st
from pathlib import Path

START = (0.,0.,0.)
def move(x, policy, age, noise):
    # Same rule searches task coordinates and the search rule's own parameters.
    a,b,c = policy
    step = math.exp(max(-6,min(2,a + b*age + c*age**2)))
    return tuple(max(-5,min(5,v+step*z)) for v,z in zip(x,noise))

def tasks(seed,n,transfer=False):
    rng=random.Random(seed)
    for _ in range(n):
        target=[rng.uniform(-4,4) for _ in START]
        weights=[10**rng.uniform(-1,1) if transfer else 1 for _ in START]
        yield target,weights,[[rng.gauss(0,1) for _ in START] for _ in range(32)]

def score(policy,batch):
    total=0
    for target,w,draws in batch:
        def loss(x):
            return sum(k*(v-t)**2 for k,v,t in zip(w,x,target))
        x=START
        best=initial=loss(x)
        for i,z in enumerate(draws):
            candidate=move(x,policy,i/31,z)
            value=loss(candidate)
            if value<best:
                x,best=candidate,value
        total+=math.log10((initial+1e-12)/(best+1e-12))
    return total/len(batch)

def evolve(seed,mode,policy=START,rounds=40):
    rng=random.Random(seed)
    trace=[]
    for i in range(rounds):
        batch=list(tasks(10000*seed+i,10))
        z=[rng.gauss(0,1) for _ in START]
        child=move(policy,policy if mode=='recursive' else START,i/(rounds-1),z)
        if mode=='random':
            child=tuple(5*math.erf(v/math.sqrt(2)) for v in z)
        gain=score(child,batch)-score(policy,batch)
        if gain>0:
            policy=child
        trace.append([i,gain,policy])
    return policy,trace

def run():
    rows=[]
    for seed in range(1,21):
        row={}
        for mode in ('initial','fixed','random','recursive'):
            p,history=(START,[]) if mode=='initial' else evolve(seed,mode)
            row[mode]=dict(policy=p,accepted=sum(g>0 for _,g,_ in history),
                test=score(p,list(tasks(900000+seed,100))),
                transfer=score(p,list(tasks(950000+seed,100,True))))
        rows.append(row)
    for m in rows[0]:
        print(m,*(round(st.mean(r[m][k] for r in rows),4)
                  for k in ('test','transfer','accepted')))
    for key in ('test','transfer'):
        for control in ('fixed','random'):
            d=[r['recursive'][key]-r[control][key] for r in rows]
            print(key,control,'wins',sum(v>0 for v in d),'mean difference',
                  round(st.mean(d),4),'95% paired t half-width',round(2.093*st.stdev(d)/math.sqrt(len(d)),4))
    Path('results.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['resume']:
        path=Path('checkpoint.json')
        if path.exists():
            state=json.loads(path.read_text())
            p=tuple(state['policy'])
            seed=state['seed']+1
        else:
            p=tuple(json.loads(Path('results.json').read_text())[0]['recursive']['policy'])
            seed=101
        child,trace=evolve(seed,'recursive',p)
        validation=list(tasks(-10000000-seed,100,True))
        before,after=score(p,validation),score(child,validation)
        selected=child if after>before else p
        print('Validation scores',before,after,'selected',selected)
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(seed=seed,policy=selected,previous=p,trace=trace)))
        temp.replace(path)
    else:
        run()
