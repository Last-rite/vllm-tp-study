"""Transport order-sensitive current-prefix features from the block-reversal control."""
import argparse
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep,observations as external_obs
from analysis.kv_long_agent_policy import roster,verified,SEAL
from analysis.kv_online_context_policy import features,cos
from analysis.kv_overnight_screen import OUT,fingerprint
from analysis.kv_rag_transfer_eval import fit_model,pred,select
from analysis.kv_selective_work import inputs,TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-order-transport-protocol.md'
FIT=OUT/'natural-order-transport-fit.json'


@lru_cache(maxsize=64)
def grams(t):
    return tuple(zip(t,t[1:]))


def compare(a,b):
    n=min(len(a),len(b));longer=max(len(a),len(b))
    matches=sum(x==y for x,y in zip(a[-n:],b[-n:])) if n else 0
    positional=matches/longer if longer else 1.
    local=np.mean([cos(a[len(a)*i//32:len(a)*(i+1)//32],b[len(b)*i//32:len(b)*(i+1)//32]) for i in range(32)])
    return np.asarray([positional,local,cos(grams(a),grams(b))])


def feature(e,obs):
    v={k:tuple(m['tokens'][:m['start']]) for k,m in e['views'].items()}
    delta=np.concatenate([compare(v['Z'],v['A'+t])-compare(v['Z'],v['B'+t]) for t in ('','2')])
    old=features(e,obs,TAU)
    enriched=np.r_[old['context'],delta]
    return dict(context=old['context'],order=enriched,order_history=np.r_[enriched,old['context_history'][-2:]])


def fit():
    dev,_=roster();p=verified('history')
    with np.load(p) as f:o={k:f[k] for k in f.files}
    y=[(o[e['id']+'/dev-truth/A'][:,0]>TAU).mean()-(o[e['id']+'/dev-truth/B'][:,0]>TAU).mean() for e in dev]
    rows=[feature(e,o) for e in dev]
    models={a:fit_model([r[a] for r in rows],y,False) for a in rows[0]}
    assert models['context']==read(SEAL)['models']['development_median']['fit']['context']
    keep(FIT,dict(protocol=digest(PROTO),dev=fingerprint([e['repo'] for e in dev]),past=digest(p),models=models))


def lock(panel):
    dest=OUT/f'natural-order-{panel}-lock.json'
    if panel=='external':assert dest.exists() or not (OUT/'long-agent-external-device-reveal-scores.npz').exists()
    es,p,obs=inputs(panel);rows=[]
    for e in es:
        x=feature(e,obs);fb=signed_input(e)[1]
        choices={a:select(float(pred(m,x[a]))*e['length'],fb) for a,m in read(FIT)['models'].items()}
        rows.append(dict(id=e['id'],choices=choices))
    keep(dest,dict(fit=digest(FIT),past=digest(p),rows=rows))


def report(panel):
    seal=OUT/f'natural-order-{panel}-lock.json';rows=read(seal)['rows']
    if panel=='primary':
        p=verified('reveal')
        with np.load(p) as f:obs={k:f[k] for k in f.files}
    else:p,obs=external_obs('reveal')
    costs={a:[] for a in ('context','order','order_history')};oracle=[]
    for r in rows:
        y=[int((obs[r['id']+'/'+w]>TAU).sum()) for w in 'AB'];oracle.append(min(y))
        for k,i in r['choices'].items():costs[k].append(y[i])
    parts={}
    for a,b in [('context','order'),('order','order_history'),('context','order_history')]:
        diff=np.asarray(costs[a])-costs[b]
        parts[b+'_over_'+a]=dict(saved=paired(diff.tolist()),switches=sum(r['choices'][a]!=r['choices'][b] for r in rows),
                                   wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    out=dict(lock=digest(seal),target=digest(p),repositories=len(rows),effects=parts,
             regret={k:float(np.mean(np.asarray(v)-oracle)) for k,v in costs.items()})
    keep(OUT/f'natural-order-{panel}-results.json',out)
    print(panel,out['regret'],{k:v['saved']['mean'] for k,v in parts.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['fit','lock','report']);ap.add_argument('panel',nargs='?',choices=['primary','external'])
    a=ap.parse_args()
    if a.action=='fit':fit()
    else:{'lock':lock,'report':report}[a.action](a.panel)
