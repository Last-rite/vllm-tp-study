"""Learn repository-weighted, swap-antisymmetric placement decisions with matched controls."""
import argparse
from collections import Counter
from hashlib import sha256
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_fresh_policy import calibration
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import context_features
from analysis.kv_overnight_device import rosters
from analysis.kv_overnight_screen import OUT,atomic_json


def features(e,prior):
    z=e['views']['Z']
    v=e['views']
    sides=[]
    for w in 'AB':
        past=v[w+'2'] if v[w+'2'] is not None else v[w]
        sides.append(context_features(z,v[w])+context_features(z,past)+[int(v[w+'2'] is not None)])
    m=prior['forecasts_ms']['metadata'];h=prior['forecasts_ms']['carry']
    g=m[0]-m[1]; innovation=h[0]-h[1]-g
    x=[*np.subtract(*sides).tolist(),g]
    sign=1 if sha256(('placebo-v1/'+e['repo']).encode()).digest()[-1]&1 else -1
    return g,dict(metadata=x,history=x+[innovation],placebo=x+[sign*innovation])


def fit(X,y,weight):
    x=np.array(X);w=np.array(weight)
    scale=np.sqrt(np.average(x*x,axis=0,weights=w));use=scale>0
    xs=x[:,use]/scale[use]
    beta=np.linalg.solve(xs.T@(w[:,None]*xs)+8*np.eye(xs.shape[1]),xs.T@(w*y))
    result=np.zeros(len(scale));result[use]=beta/scale[use]
    return result


def choose(gap,base):
    return 1-base if (gap if base==0 else -gap)>=.1 else base


def freeze():
    dev=rosters()
    seal=read(OUT/'device-lock.json');priors={r['id']:r for r in seal['rows']}
    curve,_=calibration()
    train=[r for r in dev if r['panel']=='A'];test=[r for r in dev if r['panel']=='B']
    assert not {r['repo'] for r in train}&{r['repo'] for r in test}
    xs={r['id']:features(r,priors[r['id']]) for r in dev}
    ys=[]
    with np.load(OUT/'device-reveal-scores.npz') as data:
        for r in train:
            assert r['panel']=='A'
            count=[1024-r['length']+32+int(np.count_nonzero(data[r['id']+'/'+w]>seal['threshold'])) for w in 'AB']
            ys.append(curve[count[0]]-curve[count[1]]-xs[r['id']][0])
    yc=np.asarray(ys);freq=Counter(r['repo'] for r in train)
    w=[1/freq[r['repo']] for r in train];assert abs(sum(w)-len(freq))<1e-7
    beta={arm:fit([xs[r['id']][1][arm] for r in train],yc,w) for arm in ('metadata','history','placebo')}
    rows=[]
    for t in test:
        k=t['id'];g,x=xs[k];base=priors[k]['choices']['metadata']
        pred={arm:float(g+np.asarray(x[arm])@b) for arm,b in beta.items()}
        choices={arm:choose(v,base) for arm,v in pred.items()}
        for arm,b in beta.items():
            other=float(-g-np.asarray(x[arm])@b)
            assert abs(other+pred[arm])<1e-9 and choose(other,1-base)==1-choices[arm]
        rows.append(dict(id=k,task=t['task'],repo=t['repo'],priors=t['prior_count'],pred=pred,choices=choices))
    return dict(protocol=digest(OUT/'paired-learning-protocol.md'),pre_dispatch=digest(OUT/'device-lock.json'),
                train_tasks=len(train),train_repositories=len(freq),beta={k:v.tolist() for k,v in beta.items()},rows=rows)


def evaluate():
    seal=read(OUT/'gap-lock.json');tau=read(OUT/'device-lock.json')['threshold']
    es={r['id']:r for r in rosters()};curve,_=calibration()
    rows=[]
    with np.load(OUT/'device-reveal-scores.npz') as data:
        for r in seal['rows']:
            e=es[r['id']];assert e['panel']=='B'
            y=[1024-e['length']+32+int(np.count_nonzero(data[r['id']+'/'+w]>tau)) for w in 'AB']
            rows.append(dict(r,active=y,cost=[curve[k] for k in y]))
    groups={}
    for n in (1,2):
        sub=[r for r in rows if r['priors']==n]
        if not sub:continue
        arms={}
        for arm in ('metadata','history','placebo'):
            gains=[r['cost'][r['choices']['metadata']]-r['cost'][r['choices'][arm]] for r in sub]
            repos=set(r['repo'] for r in sub);rg=[mean(v for r,v in zip(sub,gains) if r['repo']==repo) for repo in sorted(repos)]
            extremes=sorted(zip(gains,[r['task'] for r in sub]))
            arms[arm]=dict(gain=paired(gains),per_repo=paired(rg),switched=sum(r['choices'][arm]!=r['choices']['metadata'] for r in sub),
                wins=sum(v>0 for v in gains),losses=sum(v<0 for v in gains),largest=extremes[-1],smallest=extremes[0],
                absolute_signed_gap_mae_ms=mean(abs(r['pred'][arm]-(r['cost'][0]-r['cost'][1])) for r in sub))
        groups[str(n)]=dict(tasks=len(sub),repositories=len(repos),arms=arms,
             oracle_headroom=mean(r['cost'][r['choices']['metadata']]-min(r['cost']) for r in sub))
    return dict(lock=digest(OUT/'gap-lock.json'),groups=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','report'));a=p.parse_args()
    data=freeze() if a.stage=='freeze' else evaluate()
    dst=OUT/('gap-lock.json' if a.stage=='freeze' else 'gap-results.json')
    atomic_json(dst,data);print(data.get('groups',len(data.get('rows',[]))))
