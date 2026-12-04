"""Two-stage hardware labels and blind chronological policy comparison across 20 heldout families."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_order_inputs import ROOT,COHORT,PROTO
from analysis.kv_order_stream import order_features,prefix,patterns,stream
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_rag_transfer_eval import fit_model

SEAL=OUT/'retrieval-order-lock.json'


def families(kind):
    key='development' if kind=='history' else 'test';src=ROOT/(key+'.json.gz');cohort=read(COHORT)
    assert digest(src)==cohort['private'][key]
    rows=private_rows(src);wanted=cohort['development' if kind=='history' else 'heldout']
    assert {r['id'] for r in rows}==set(wanted)
    return rows


def tasks(kind):
    result=[]
    for f in families(kind):
        for e in f['legs']:
            v=e['views'];views=v if kind=='reveal' else dict(A=v['A'],B=v['B'],A2=v['Z'],B2=v['Z'])
            result.append(dict(e,views=views))
    assert len(result)==(288 if kind=='history' else 480)
    return result


def checked(kind):
    root=stage_dir(kind,'order');src=OUT/f'order-device-{kind}-scores.npz';r=read(OUT/f'order-device-{kind}-accounting.json')
    assert digest(root/'checksums')==r['inputs'] and digest(src)==r['scores_sha256']
    envelope=private_rows(root/'probe.json.gz')
    assert envelope['cases']==tasks(kind)
    if kind=='reveal':assert envelope['decision_sha256']==digest(SEAL)
    return src


def fit():
    history=checked('history');thresholds={}
    with np.load(history) as raw:
        dev=families('history')
        for t,d in read(OUT/'rag-fit-lock.json')['arms'].items():
            tau=d['threshold'];xx=[];yy=[]
            for f in dev:
                for e in f['legs']:
                    z=prefix(e['views']['Z'])
                    for w in 'AB':
                        d=raw[e['id']+'/'+w];assert d.shape==(320,) and np.isfinite(d).all()
                        xx.append(order_features(z,prefix(e['views'][w])))
                        yy.append(np.mean(d>tau))
            thresholds[t]=dict(tau=tau,model=fit_model(xx,yy,True))
    ids=read(COHORT)['heldout'];plans={f:patterns(f) for f in ids}
    bundle=dict(cohort=digest(COHORT),history=digest(history),protocol=digest(PROTO),router=digest(Path('analysis/kv_order_stream.py')),
                groups=thresholds,plans=plans)
    if SEAL.exists():assert read(SEAL)==bundle
    else:atomic_json(SEAL,bundle)


def report():
    seal=read(SEAL);assert seal['cohort']==digest(COHORT) and seal['router']==digest(Path('analysis/kv_order_stream.py'))
    path=checked('reveal');arms=('geometry','bag','context','residual','carry')
    with np.load(path) as raw:
        blocks=[]
        for f in families('reveal'):
            for t,trained in seal['groups'].items():
                for name,schedule in seal['plans'][f['id']].items():
                    queries=[f['legs'][2*i+w] for i,w in enumerate(schedule)]
                    truth=np.array([[np.count_nonzero(raw[q['id']+'/'+w]>trained['tau']) for w in 'AB'] for q in queries])
                    assert truth.shape==(12,2)
                    values={}
                    for arm in arms:
                        calls=[]
                        def feedback(i,w):
                            assert i==len(calls);calls.append((i,w));return int(truth[i,w])
                        log=stream(queries,arm,trained['model'],feedback);assert len(calls)==12
                        # Arbitrarily replace every unselected potential outcome. Only the one executed arm is observable.
                        changed=truth.copy()
                        for ix,w in calls:changed[ix,1-w]=(int(truth[ix,1-w])+161)%321
                        assert stream(queries,arm,trained['model'],lambda i,w:int(changed[i,w]))==log
                        # Alter everything after the first five steps. Earlier dispatch and feedback must remain identical.
                        assert stream(iter(queries[:5]),arm,trained['model'],lambda i,w:int(truth[i,w]))==log[:5]
                        values[arm]=dict(cost=mean(r['failed'] for r in log[2:]),routes=[r['chosen'] for r in log],
                                        oracle_gap=float(np.mean([r['failed']-min(y) for r,y in zip(log[2:],truth[2:])])),
                                        observations=sum(1 for _ in calls))
                    blocks.append(dict(family=f['id'],threshold=t,schedule=name,arms=values,oracle=float(truth[2:].min(1).mean())))
    summary={}
    for t in seal['groups']:
        summary[t]={}
        for cond in next(iter(seal['plans'].values())):
            rows=[r for r in blocks if r['threshold']==t and r['schedule']==cond];assert len(rows)==20
            base=[r['arms']['context'] for r in rows]
            summary[t][cond]={}
            for arm in arms:
                ds=[r['arms'][arm] for r in rows];gains=[b['cost']-v['cost'] for b,v in zip(base,ds)]
                summary[t][cond][arm]=dict(mean_rows=mean(v['cost'] for v in ds),saving_vs_context=paired(gains),
                                            oracle_headroom=mean(v['oracle_gap'] for v in ds),
                                            changed_families=sum(a!=0 for a in gains),route_changes=sum(sum(x!=y for x,y in zip(b['routes'][2:],v['routes'][2:])) for b,v in zip(base,ds)))
    d=summary['development_median']['persistent']['residual']
    qualifies=d['saving_vs_context']['mean']>=4 and d['saving_vs_context']['family_bootstrap_95'][0]>0 and d['changed_families']>=8
    return dict(lock=digest(SEAL),target=digest(path),groups=summary,families=blocks,physical_timing_eligible=qualifies)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['history','lock','reveal','report']);kind=ap.parse_args().stage
    if kind=='lock':fit()
    elif kind=='report':
        d=report();atomic_json(OUT/'retrieval-order-results.json',d)
        for k,v in d['groups']['development_median'].items():print(k,v['residual'])
    else:prepare_inputs(kind,tasks(kind),'order',digest(SEAL) if kind=='reveal' else None)
