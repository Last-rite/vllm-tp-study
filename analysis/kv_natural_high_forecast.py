"""Reconstruct predictions from completed feedback and test rare high-reuse alerts."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_count_calibration import FIT
from analysis.kv_natural_executor_calibration import INITIAL, INDEPENDENT
from analysis.kv_natural_high_reuse import STAGE as HIST
from analysis.kv_one_resident_dispatch import run
from analysis.kv_overnight_screen import OUT, PRIVATE, fingerprint

STAGE='natural-high-reuse-forecast'
PROTO=OUT/(STAGE+'-protocol.md')
LOCK=OUT/(STAGE+'-predictions.json')
ARMS=('metadata','history','carry','bound')


def capture(pair):
    tag,external=pair
    run(tag,external,capture='forecasts')
    return tag


def lock():
    groups={tag:group for group,p in [('initial',INITIAL),('independent',INDEPENDENT)] for tag in read(p)['segments']}
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(capture, [(t,g=='independent') for t,g in groups.items()]))
    rows=[]
    paths={}
    for tag,group in groups.items():
        f=read(PRIVATE/f'one-resident-forecasts-{tag}.json')
        old=read(PRIVATE/f'one-resident-service-{tag}.json')
        assert f['path']==old['path']
        paths[tag]=f['path']
        for v,r in zip(f['rows'],old['rows'],strict=True):
            assert all(v[k]==x for k,x in r.items()) and v['prior_complete']<=v['time']
            rows.append(dict(id=fingerprint(tag,r['origin'],r['target'],r['unit']),tag=tag,panel=group,
                             generation=r['origin'],prior=v['last'],N=v['N'],**{k:v[k] for k in ARMS}))
    keep(LOCK,dict(paths=paths,train=digest(FIT),protocol=digest(PROTO),rows=rows))


def score(values, positives, threshold, frozen):
    rank=np.argsort(-values,kind='stable')
    x=values[rank];y=positives[rank]
    boundaries=np.r_[np.where(x[:-1]!=x[1:])[0],len(x)-1]
    true=np.cumsum(y)[boundaries]
    ap=float(np.dot(np.diff(np.r_[0,true]),true/(boundaries+1))/y.sum()) if y.any() else None
    def alerts(t):
        pred=values>=t
        tp=int((pred & positives).sum())
        fp=int((pred & ~positives).sum())
        return dict(tp=tp,fp=fp,fn=int(y.sum()-tp),precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(y.sum()) if y.any() else None)
    return dict(average_precision=ap,same_threshold=alerts(threshold),initial_top_five_pct=alerts(frozen))


def report():
    locked=read(LOCK)
    population=OUT/(HIST+'-population.json')
    measured=read(population)
    vals={r['id']:r for r in measured['rows']}
    assert set(vals)=={r['id'] for r in locked['rows']} and locked['paths']==measured['paths']
    first=[v for v in locked['rows'] if v['panel']=='initial']
    cutoff={a:float(np.quantile([r[a] for r in first],.95,method='higher')) for a in ARMS}
    panels={}
    for panel in ('initial','independent'):
        rows=[v for v in locked['rows'] if v['panel']==panel]
        assert all(v['N']==vals[v['id']]['N'] for v in rows)
        actual=np.asarray([vals[v['id']]['accepted']/v['N'] for v in rows])
        denominator=sum(read(OUT/'one-resident-dispatch'/f'{t}-8-70-50-6241.json')['N'] for t in {r['tag'] for r in rows})
        stats={}
        for threshold in (.1,.2,.3):
            y=actual>=threshold
            stats[str(threshold)]=dict(positives=int(y.sum()),fraction_of_eligible=float(y.mean()),
                fraction_of_arrivals=float(y.sum()/denominator),arms={a:score(np.asarray([r[a] for r in rows]),y,threshold,cutoff[a]) for a in ARMS})
        panels[panel]=dict(eligible=len(rows),original_arrivals=denominator,thresholds=stats)
    result=dict(predictions=digest(LOCK),targets=digest(population),panels=panels,cutoff=cutoff)
    keep(OUT/(STAGE+'-results.json'),result)
    print({p:{k:v['positives'] for k,v in s['thresholds'].items()} for p,s in panels.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['lock','report'])
    {'lock':lock,'report':report}[p.parse_args().mode]()
