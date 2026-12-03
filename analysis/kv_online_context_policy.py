"""Perform a leakage-isolated signed ranking experiment on reachable two-span requests."""
import argparse
from collections import Counter
from functools import lru_cache
import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_multiple_policy import evaluate,fit_cohort,lock
from analysis.kv_online_context_inputs import COHORT,PROTO,TRIAL
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_rag_attention_transport import independent
from analysis.kv_rag_transfer_eval import cases,fit_model,pred,select
from analysis.kv_wrapped_quality_policy import signed_input

FIT=OUT/'online-context-fit.json'
SEAL=OUT/'online-context-choices.json'


def tasks(kind):
    path=TRIAL/(kind+'.json.gz');assert read(COHORT)['private'][kind]==digest(path)
    return private_rows(path)


@lru_cache(maxsize=2048)
def bag(tokens):
    counts=Counter(tokens);length=np.sqrt(sum(v*v for v in counts.values()))
    return {k:v/length for k,v in counts.items()} if length else {}


def cos(a,b):
    if not a or not b:return float(a==b)
    x,y=bag(a),bag(b)
    if len(x)>len(y):x,y=y,x
    return sum(v*y.get(k,0.) for k,v in x.items())


def context(z,p):
    # Four equal windows preserve coarse order even when the prefix lengths differ.
    zs=[len(z)*i//4 for i in range(5)];ps=[len(p)*i//4 for i in range(5)]
    return [cos(z,p),cos(z[-512:],p[-512:]),sum(cos(z[zs[i]:zs[i+1]],p[ps[i]:ps[i+1]]) for i in range(4))/4]


def features(e,previous,tau):
    fractions=[float((previous[e['id']+'/'+w][:,0]>tau).mean()) for w in 'AB']
    return fraction_features(e,fractions)


def fraction_features(e,fractions):
    x,_=signed_input(e);vv=e['views'];early={w:tuple(v['tokens'][:v['start']]) for w,v in vv.items()}
    docs=[];hist=[];frac=[]
    for w in 'AB':
        origin=context(early['Z'],early[w]);prior=context(early['Z'],early[w+'2'])
        rate=fractions['AB'.index(w)]
        docs.append(origin+prior);hist.append([rate,rate*prior[0]]);frac.append(rate)
    delta=np.asarray(docs[0])-docs[1];ob=np.asarray(hist[0])-hist[1]
    return dict(context=np.r_[x,delta],context_history=np.r_[x,delta,ob],carry=frac[0]-frac[1])


def train():
    c=read(COHORT);fit=fit_cohort(c,COHORT);train=[r for r in cases()+independent() if r['id'] in c['train_ids']]
    assert [r['id'] for r in train]==c['train_ids']
    with np.load(OUT/'row-history-device-history-scores.npz') as h:
        y={}
        for src in ('rag','transport'):
            with np.load(OUT/(src+'-device-reveal-scores.npz')) as rr:
                y.update({e['id']+'/'+w:rr[e['id']+'/'+w] for e in train for w in 'AB' if e['id']+'/'+w in rr})
        for name,r in fit['operating_points'].items():
            tau=r['tau'];data=[features(e,h,tau) for e in train]
            targets=[np.mean(y[e['id']+'/A']>tau)-np.mean(y[e['id']+'/B']>tau) for e in train]
            r['context_models']={a:fit_model([d[a] for d in data],targets,False) for a in ('context','context_history')}
    return fit


def checked(kind):
    base='online-context-device-'+kind
    f=OUT/(base+'-scores.npz');receipt=read(OUT/(base+'-accounting.json'));folder=stage_dir(kind,'online-context')
    assert receipt['inputs']==digest(folder/'checksums') and digest(f)==receipt['scores_sha256']
    payload=private_rows(folder/'probe.json.gz')
    assert payload['cases']==tasks(kind)
    if kind=='reveal':assert payload['decision_sha256']==digest(SEAL)
    return f


def choices():
    program=read(FIT);rows=tasks('tasks');src=checked('history')
    assert program['cohort']==digest(COHORT)
    with np.load(src) as h:
        picks=lock(rows,h,program)
        for name,entries in picks.items():
            model=program['operating_points'][name]
            for req,entry in zip(rows,entries,strict=True):
                assert entry['id']==req['id'];direction=sum(s['source_suffix_a_minus_b'] for s in entry['spans'])<0
                gaps=dict(context=0.,context_history=0.,carry=0.)
                for s in req['spans']:
                    d=features(s,h,model['tau'])
                    for arm in gaps:gaps[arm]+=s['length']*(d[arm] if arm=='carry' else float(pred(model['context_models'][arm],d[arm])))
                for arm,g in gaps.items():
                    entry['decision']['choices'][arm]=select(g,int(direction))
                    entry['decision']['gaps'][arm]=g
    out=dict(fit=digest(FIT),history=digest(src),arms=picks,protocol=digest(PROTO))
    if SEAL.exists():assert read(SEAL)==out
    else:atomic_json(SEAL,out)


def report():
    sealed=read(SEAL);fit=read(FIT);current=checked('reveal');assert sealed['fit']==digest(FIT) and sealed['history']==digest(checked('history'))
    with np.load(current) as data:groups=evaluate(tasks('tasks'),sealed['arms'],fit,data)
    for g in groups.values():
        rows=g['rows'];est={};ref='context_history'
        for arm in rows[0]['selected_repairs']:
            costs=[r['selected_repairs'][arm] for r in rows];saving=[v-r['selected_repairs'][ref] for r,v in zip(rows,costs)]
            est[arm]=dict(mean_repair=float(np.mean(costs)),oracle_headroom=paired([v-min(r['distinct_row_totals']) for r,v in zip(rows,costs)]),
                          advantage_of_history_context=paired(saving),wins=sum(v>0 for v in saving),losses=sum(v<0 for v in saving))
        g['comparisons']=est
    primary=groups['development_median']['comparisons']
    qualifies=all(primary[a]['advantage_of_history_context']['mean']>=4 and primary[a]['advantage_of_history_context']['family_bootstrap_95'][0]>0 for a in ('signed_metadata','context')) and primary['context']['wins']+primary['context']['losses']>=8
    return dict(cohort=digest(COHORT),lock=digest(SEAL),current=digest(current),arms=groups,physical_timing_eligible=qualifies)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['fit','history','lock','reveal','report']);a=ap.parse_args().stage
    if a=='fit':atomic_json(FIT,train())
    elif a=='lock':choices()
    elif a=='report':
        d=report();atomic_json(OUT/'online-context-results.json',d)
        for n,g in d['arms'].items():print(n,len(g['rows']),{a:c['advantage_of_history_context']['mean'] for a,c in g['comparisons'].items()})
    else:prepare_inputs(a,tasks(a),'online-context',digest(SEAL) if a=='reveal' else None)
