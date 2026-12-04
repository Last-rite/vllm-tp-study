"""Complete the preregistered 48-article question intervention on H100."""
import argparse
from statistics import mean
import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_fixed_question import cases,decide,summarize,variants
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows

SEAL=OUT/'question-hardware-lock.json'
PROTO=OUT/'question-hardware-protocol.md'


def inputs(kind):
    rows=[]
    for e in cases():
        for q,edited in variants(e):
            views=edited['views']
            if kind=='history':
                rows.append(dict(id=e['id'],length=e['length'],views={w:views[w] for w in ('A','B','A2','B2')}))
                break
            rows.append(dict(id=e['id']+'/'+q,length=e['length'],views={w:views[w] for w in ('A','B','Z')}))
    assert len(rows)==(48 if kind=='history' else 144)
    return rows


def verified(kind):
    p=OUT/f'question-device-{kind}-scores.npz';receipt=read(OUT/f'question-device-{kind}-accounting.json')
    assert receipt['scores_sha256']==digest(p)
    folder=stage_dir(kind,'question');manifest=private_rows(folder/'probe.json.gz')
    assert receipt['inputs']==digest(folder/'checksums') and manifest['cases']==inputs(kind)
    if kind=='reveal':assert manifest['decision_sha256']==digest(SEAL)
    return p


def lock():
    p=verified('history');choices={}
    with np.load(p) as raw:
        assert len(raw.files)==96
        for e in cases():
            h={w:raw[e['id']+'/'+w] for w in 'AB'}
            assert all(v.shape==(e['length'],3) and np.isfinite(v).all() for v in h.values())
            choices[e['id']]=decide(e,h)
    lists=[read(p)['id'] for p in sorted((OUT/'cpu-question').glob('case-*/result.json'))]
    assert len(lists)==len(set(lists))==3
    value=dict(protocol=digest(PROTO),cohort=digest(OUT/'question-cohort.json'),fit=digest(OUT/'row-history-lock.json'),
               history=digest(p),known_cpu=lists,decisions=choices)
    if SEAL.exists():assert read(SEAL)==value
    else:atomic_json(SEAL,value)


def diagnostics(rows,name):
    outcome=[r['outcomes'][name] for r in rows];gaps=[[v[q]['failed'][0]-v[q]['failed'][1] for q in 'AB'] for v in outcome]
    gain=[(abs(a)+abs(b)-abs(a+b))/4 for a,b in gaps]
    return dict(articles=len(gaps),opposite_strict=sum(a*b<0 for a,b in gaps),opposite_at_least_five=sum(a*b<0 and min(abs(a),abs(b))>=5 for a,b in gaps),
                oracle_over_best_fixed=paired(gain),absolute_gap_shift=paired([abs(a-b) for a,b in gaps]),
                policy_changes={arm:sum(r['A']['choices'][arm]!=r['B']['choices'][arm] for r in outcome) for arm in outcome[0]['A']['choices']})


def report():
    sealed=read(SEAL);p=verified('reveal');rows=[];concordance=[]
    prior=verified('history');assert digest(prior)==sealed['history']
    known=set(sealed['known_cpu'])
    with np.load(p) as src:
        for e in cases():
            ident=e['id'];target={}
            for q in 'ABC':
                assert src[ident+'/'+q+'/v_drift'].item()==0.
                for w in 'AB':
                    v=src[ident+'/'+q+'/'+w];assert v.shape==(e['length'],) and np.isfinite(v).all()
                    target[q+w]=v
            arms={}
            for name,d in sealed['decisions'][ident].items():
                arms[name]={q:dict(choices=d['variants'][q],failed=[int((target[q+w]>d['tau']).sum()) for w in 'AB']) for q in 'ABC'}
            rows.append(dict(id=ident,outcomes=arms))
            if ident in known:
                i=len(rows)-1;d=read(OUT/'cpu-question'/f'case-{i:03d}'/'result.json');assert d['id']==ident
                for t,current in arms.items():
                    for q in 'ABC':
                        old=d['outcomes'][t][q]
                        concordance.append(dict(id=ident,t=t,q=q,choice_agrees=old['choices']==current[q]['choices'],
                                               cpu_minus_gpu=(np.array(old['failed'])-current[q]['failed']).tolist()))
        assert len(src.files)==48*9
    groups={}
    for key,r in [('all',rows),('previously_unmeasured',[r for r in rows if r['id'] not in known])]:
        groups[key]=dict(contrasts=summarize(r),adaptation={t:diagnostics(r,t) for t in r[0]['outcomes']})
    return dict(protocol=digest(PROTO),seal=digest(SEAL),targets=digest(p),max_target_V_drift=0.,groups=groups,concordance=concordance,rows=rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['history','lock','reveal','report']);a=ap.parse_args()
    if a.stage=='lock':lock()
    elif a.stage=='report':
        d=report();atomic_json(OUT/'question-hardware-results.json',d);print(d['groups']['previously_unmeasured']['adaptation'])
    else:prepare_inputs(a.stage,inputs(a.stage),'question',digest(SEAL) if a.stage=='reveal' else None)
