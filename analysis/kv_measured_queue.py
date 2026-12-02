"""Queue-aware counterfactuals with empirical physical service and pre-dispatch-only decisions."""
from collections import deque
from statistics import mean,median
import argparse

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json

LOADS=(.25,.50,.70,.85,.95)
ARMS=('signed_metadata','mse','row_metadata','round_robin')
WARM=128
N=1152


def destination(outstanding,preferred,queue_first):
    # These lengths contain only previously arrived jobs that have not yet finished.
    a,b=outstanding
    if queue_first and a!=b:return int(a>b)
    return preferred


def stream(arrivals,families,mapping,choice,service,queue_first=True):
    waiting=(deque(),deque());lat=np.empty(len(arrivals));svc=np.empty_like(lat);wait=np.empty_like(lat)
    stations=np.empty(len(lat),dtype=np.int8);ties=0;busy=[0.,0.];last=arrivals[WARM]
    for i,(t,f) in enumerate(zip(arrivals,families)):
        for queue in waiting:
            while queue and queue[0]<=t:queue.popleft()
        lengths=(len(waiting[0]),len(waiting[1]));flip=mapping[f]
        preference=(i%2) if choice is None else int(choice[f])^flip
        station=destination(lengths,preference,queue_first);logical=station^flip
        queue=waiting[station];dur=service[f,station,logical]
        start=max(queue[-1],t) if queue else t
        stop=start+dur;queue.append(stop);stations[i]=station
        lat[i]=stop-t;svc[i]=dur;wait[i]=start-t
        busy[station]+=max(0.,stop-max(start,arrivals[WARM]));last=max(last,stop)
        if i>=WARM:ties+=(lengths[0]==lengths[1])
    window=last-arrivals[WARM]
    def stats(s):
        return dict(mean_ttft_ms=float(lat[s].mean()),p50_ttft_ms=float(np.median(lat[s])),
                  p95_ttft_ms=float(np.quantile(lat[s],.95)),mean_service_ms=float(svc[s].mean()),mean_wait_ms=float(wait[s].mean()))
    return dict(stats(slice(WARM,None)),cold_start_p95=float(np.quantile(lat,.95)),tie_rate=ties/(len(arrivals)-WARM),
                utilization=(busy[0]+busy[1])/(2*window),throughput_rps=(len(arrivals)-WARM)*1000/window),stations[WARM:]


def inputs():
    devices=[read(OUT/f'physical-swap-device-{n}.json') for n in range(2)]
    locks=read(OUT/'row-history-lock.json')['arms']['development_median']['rows'];ids=[r['id'] for r in locks]
    service=np.zeros((len(ids),2,2))
    for j,d in enumerate(devices):
        assert d['rank']==j and [r['id'] for r in d['rows']]==ids
        for i,r in enumerate(d['rows']):
            assert all(v['disagree']==0 for v in r['flags'].values())
            for k,w in enumerate('AB'):
                times=[a['wall_ms'] for g in r['samples'] for a in g if a['worker']==w]
                assert len(times)==6;service[i,j,k]=median(times)
    choices={k:(None if k=='round_robin' else np.array([r['choices'][k] for r in locks])) for k in ARMS}
    return ids,service,choices


def trace(seed,available,offered,service):
    rng=np.random.default_rng(seed)
    gap=service[available].mean()/(2*offered)
    times=np.cumsum(rng.exponential(gap,N));families=rng.choice(available,N)
    mapping=rng.integers(0,2,len(service),dtype=int)
    return times,families,mapping


def sample(seed,avail,load,service,choices,all_arms=True,queue_first=True):
    t,ids,assign=trace(seed,avail,load,service)
    traces=[]
    for flip in (False,True):
        m=(1-assign if flip else assign)
        results={};baseline=None
        for arm in (ARMS if all_arms else ARMS[:2]):
            d,stations=stream(t,ids,m,choices[arm],service,queue_first)
            if arm=='signed_metadata':baseline=stations
            d['agreement_with_metadata']=float((stations==baseline).mean())
            results[arm]=d
        traces.append(results)
    return {a:{k:(traces[0][a][k]+traces[1][a][k])/2 for k in d} for a,d in traces[0].items()}


def summarize(samples):
    means={a:{k:mean(s[a][k] for s in samples) for k in d} for a,d in samples[0].items()}
    deltas={a:{k:paired([s['signed_metadata'][k]-s[a][k] for s in samples]) for k in (
            'mean_ttft_ms','p50_ttft_ms','p95_ttft_ms','mean_wait_ms','mean_service_ms')} for a in samples[0]}
    return dict(arm_means=means,metadata_minus=deltas,seeds=len(samples))


def main_run():
    ids,physical,choices=inputs();all_ids=np.arange(len(ids));results={}
    for load in LOADS:
        curves={}
        for model,service in [('physical',physical),('balanced',np.repeat(physical.mean(axis=1,keepdims=True),2,axis=1))]:
            for method in ([True,False] if model=='physical' else [True]):
                traces=[sample(571301+s,all_ids,load,service,choices,queue_first=method) for s in range(64)]
                curves[model+('-queue' if method else '-always')]=summarize(traces)
        results[str(load)]=curves
        atomic_json(OUT/'queue-study'/f'load-{int(100*load)}.json',curves);print(load,'ready',flush=True)
    return results


def family_uncertainty():
    ids,physical,choices=inputs();effects=[]
    for i in range(256):
        sample_ids=np.random.default_rng(140371+i).integers(0,len(ids),len(ids))
        trials=[sample(571301+s,sample_ids,.70,physical,choices,all_arms=False) for s in range(8)]
        effects.append(mean(r['signed_metadata']['p95_ttft_ms']-r['mse']['p95_ttft_ms'] for r in trials))
        if (i+1)%32==0:
            atomic_json(OUT/'queue-study'/'family-bootstrap.json',dict(draws=len(effects),per_family_draw=8,p95_savings=effects))
            print('family draws',i+1,flush=True)
    return dict(draws=len(effects),per_draw_seeds=8,percentile_95_ms=np.quantile(effects,[.025,.975]).tolist(),mean_p95_ms=mean(effects))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('streams','family'));a=p.parse_args()
    if a.stage=='streams':main_run()
    else:
        uncertainty=family_uncertainty();contents={str(v):read(OUT/'queue-study'/f'load-{int(100*v)}.json') for v in LOADS}
        atomic_json(OUT/'queue-study-results.json',dict(protocol=digest(OUT/'queue-service-protocol.md'),physical=digest(OUT/'physical-swap-result.json'),
            source=contents,family_uncertainty=uncertainty))
