"""Transport a common isotonic calibration to the same held-out pre-dispatch predictions."""
import argparse
from collections import defaultdict
import numpy as np
from scipy.optimize import isotonic_regression
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_high_forecast import LOCK as OLD_LOCK
from analysis.kv_natural_high_reuse import STAGE as CALIB
from analysis.kv_natural_recurring_mode import STAGE as FAMILIAR,DESIGN as PRIOR,LOCK as PREVIOUS,TEST as PREV_TEST
from analysis.kv_natural_fresh_mode import save_packet,collect,submit
from analysis.kv_overnight_screen import OUT,PRIVATE,fingerprint

STAGE='natural-calibrated-mode'
PROTO=OUT/(STAGE+'-protocol.md');LOCK=OUT/(STAGE+'-decisions.json');SEAL=OUT/(STAGE+'-design.json')
ARMS=('metadata','history')


def fit(x,y):
    u,ix,counts=np.unique(x,return_inverse=True,return_counts=True)
    av=np.bincount(ix,weights=y)/counts
    knots=isotonic_regression(av,weights=counts).x
    return u,knots


def lock():
    orig=read(OLD_LOCK);labels=read(OUT/(CALIB+'-population.json'));prior=read(PREVIOUS);known=read(PREV_TEST)
    target={r['id']:r for r in labels['rows']};old_targets={r['target'] for r in labels['rows']}
    assert not (old_targets & {r['target'] for r in prior['rows']})
    assert orig['paths']==labels['paths']
    y=[target[r['id']]['accepted']/r['N'] for r in orig['rows']]
    co={a:fit([r[a] for r in orig['rows']],y) for a in ARMS}
    rows=[]
    for r in prior['rows']:
        vals={a:float(np.interp(r['predicted'][a],*co[a])) for a in ARMS}
        rows.append(dict(r,calibrated=vals,which={a:int(v>=.2) for a,v in vals.items()}))
    need=[r for r in rows if r['which']['metadata']!=r['which']['history']]
    seen={r['id'] for r in known['rows']}
    extra=[r for r in need if r['id'] not in seen]
    pick=sorted(extra,key=lambda r:fingerprint('extra-calibrated-mode',r['id']))[:6]
    keep(LOCK,dict(protocol=digest(PROTO),train_choices=digest(OLD_LOCK),train_labels=digest(OUT/(CALIB+'-population.json')),
         frame=digest(PREVIOUS),rows=rows,extra_unique=len(extra),all_disagreements=len(need),
         fits={a:[v.tolist() for v in co[a]] for a in ARMS},extras=[r['id'] for r in pick]))
    keep(SEAL,dict(decisions=digest(LOCK),rows=pick))
    if pick:save_packet(STAGE,SEAL,pick,False)
    print('original disagreements',len(seen),'calibrated',len(need),'extra',len(extra),'selected',len(pick),flush=True)


def report():
    l=read(LOCK);rr=read(OUT/(FAMILIAR+'-results.json'));shares={r['prior']:r['inclusion'] for r in read(PRIOR)['rows']}
    costs={k:v['anchor_saved_ms'] for k,v in rr['per_case'].items()};extra=set(l['extras'])
    if extra:
        raw=read(OUT/(STAGE+'-raw.json'));assert raw['design']==digest(SEAL)
        assert {r['id'] for r in raw['rows']}==extra
        for r in raw['rows']:
            assert all(len(v)==8 for v in r['timing'].values())
            costs[r['id']]=float(np.median(r['timing']['dense'])-np.median(r['timing']['anchor']))
    diff=defaultdict(float);by=defaultdict(float);alerts=defaultdict(int);unpriced=0
    raw_saved=0.
    for r in l['rows']:
        n=len(r['ordinals']);actions=r['which']
        for a,x in actions.items():alerts[a]+=n*x
        if actions['metadata']==actions['history']:continue
        if r['id'] not in costs:unpriced+=1;continue
        prob2=len(extra)/l['extra_unique'] if r['id'] in extra else 1.
        delta=(actions['history']-actions['metadata'])*costs[r['id']]*n
        raw_saved+=delta
        gain=delta/(shares[r['prior']]*prob2);by[r['repo']]+=gain
    val=dict(lock=digest(LOCK),original=rr['original'],compared=l['all_disagreements']-unpriced,
        unpriced_disagreement_cases=unpriced,alerts=dict(alerts),measured_sample_ms_saved=raw_saved,
        estimated_ms_per_original_arrival=sum(by.values())/rr['original'],estimated_ms_by_repo=dict(by))
    keep(OUT/(STAGE+'-results.json'),val);print(val)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['lock','submit','collect','report'])
    {'lock':lock,'submit':lambda:submit(PRIVATE/STAGE,STAGE,4) if read(SEAL)['rows'] else print('no extra acquisition'),
     'collect':lambda:collect(PRIVATE/STAGE,STAGE,SEAL,'anchor.json'),'report':report}[p.parse_args().mode]()
