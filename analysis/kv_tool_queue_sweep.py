"""Paired, own-state FIFO queue sensitivity with two independently varied uses of history."""
import argparse
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,digest,read
from analysis.kv_long_agent_policy import COHORT as TRAIN,SEAL as MODEL
from analysis.kv_natural_count_calibration import FIT as COUNT_FIT
from analysis.kv_natural_tool_stream_inputs import ROOT,SEAL
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_online_context_policy import context
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint,private_rows
from analysis.kv_rag_transfer_eval import meta,pred
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_tool_queue_model import Model
from analysis.kv_tool_schedule_sweep import lanes

PROTO=OUT/'tool-closed-loop-protocol.md';FORECAST_PROTO=OUT/'tool-queue-forecast-protocol.md'
PUB=OUT/'natural-closed-loop';SEEDS=(6241,20947,71261)


def run(tag,deadline):
    cfg=read(SEAL);assert tag in cfg['segments'];d=private_rows(ROOT/(tag+'.json.gz'));streams=lanes(tag,d)
    events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
    N=len(events);length=sum(r.length for r in events)
    idx={u:{h:i for i,h in enumerate(ids)} for u,ids in d['units'].items()};rc=read(OUT/'natural-path-mask-concordance.json')
    raw=OUT/(STAGE+'-scores.npz');assert digest(raw)==rc['source']
    with np.load(raw) as f:masks={u:f[tag+'/'+u] for u in d['units']}
    @lru_cache(maxsize=4096)
    def accepted(u,h,z,n,seen):
        if h==z:return seen
        v=masks[u][idx[u][z],idx[u][h]];return int(np.unpackbits(v,bitorder='little',count=n)[n-seen:].sum())
    @lru_cache(maxsize=4096)
    def absolute_features(o,l,z,n):
        views=d['views']
        v={k:views[h] for k,h in [('A',o),('B',o),('A2',l),('B2',l),('Z',z)]}
        e=dict(views=v,length=n);early={k:tuple(t['tokens'][:t['start']]) for k,t in v.items()}
        oc=context(early['Z'],early['A']);pc=context(early['Z'],early['A2'])
        a,b,c=v['A'],v['A2'],v['Z']
        return np.r_[meta(e)[0],np.log(ratios(e)[0]),oc,pc,np.log1p([n,len(c['tokens']),c['start'],len(a['tokens']),a['start'],len(b['tokens']),b['start']])],pc[0]
    countmodels=read(COUNT_FIT)['models']
    def estimator(arm):
        if arm=='size':return None
        def apply(o,l,z,n,failures):
            x,c=absolute_features(o,l,z,n)
            if arm=='history':
                rate=failures/n;x=np.r_[x,rate,rate*c]
            return float(np.clip(pred(countmodels[arm],x),0,1))
        return apply
    fit=read(MODEL)['models']['development_median']['fit'];co=read(TRAIN);train=set(co['development']);banned={r['repo'] for r in co['rows'] if r['id'] in train}
    base=read(OUT/'natural-tool-causal-paths.json')['individual']
    arms=[(a,b) for b in ('size','metadata','history') for a in ('context','history')]
    cond=[(w,r,g,s) for w in (8,32) for r in (25,70,95) for g in (0,50,85) for s in SEEDS]
    cond.sort(key=lambda t:(0 if t[:3]==(8,70,50) else 1,fingerprint('queue-sweep-order',*t)))
    for width,rho,g,seed in cond:
        if time.time()>=deadline:return
        out=PUB/f'{tag}-{width}-{rho}-{g}-{seed}.json'
        if out.exists():continue
        gamma=g/100;total=base[f'{tag}/{width}/0']['arms']['affinity']['work']
        Dmean=64+(length-total[0]-gamma*(total[2]-total[0]))/N
        mean_think=Dmean*(width/(2*rho/100)-1)
        rng=np.random.default_rng(int(fingerprint('closed-tool-times-v1',tag,seed)[:16],16))
        think=rng.exponential(mean_think,N);initial=rng.exponential(mean_think,N)
        reports={};baseline={}
        for placement,forecast in arms:
            a=Model(events,d['views'],fit,banned,accepted,streams,think,initial,width,gamma,placement,forecast_cost=estimator(forecast))
            report=a.run()
            # A per-event digest detects timing or worker changes even when a scalar percentile is unchanged.
            ids=fingerprint(a.routes.tolist());times=fingerprint(a.end_times.tolist(),a.arrivals.tolist())
            if gamma==0 and baseline:assert baseline==(ids,times)
            if gamma==0:baseline=(ids,times)
            reports[placement+'/'+forecast]=dict(metrics=report,route=ids,times=times)
        atomic_json(out,dict(protocol=digest(PROTO),forecast_protocol=digest(FORECAST_PROTO),mask=rc['source'],tag=tag,width=width,
                     load=rho,gamma=gamma,seed=seed,arrivals=N,mean_think=mean_think,arms=reports))
        if (width,rho,g)==(8,70,50):print(datetime.now().isoformat(timespec='seconds'),out.name,
             [round(reports[a]['metrics']['p95'],2) for a in ('context/size','history/size','context/metadata','context/history')],flush=True)


def summarize():
    tags=read(SEAL)['segments'];groups=defaultdict(list)
    for f in PUB.glob('*.json'):
        v=read(f);assert v['protocol']==digest(PROTO) and v['forecast_protocol']==digest(FORECAST_PROTO)
        groups[(v['width'],v['load'],v['gamma'])].append(v)
    out={}
    for k,rs in sorted(groups.items()):
        assert len({(r['tag'],r['seed']) for r in rs})==len(rs)
        metrics={}
        comparisons=[('incoming_only','context/size','history/size'),('queued_only','context/metadata','context/history'),
           ('both','context/metadata','history/history'),('queued_on_history_placement','history/metadata','history/history')]
        for name,left,right in comparisons:
            pairs=[(r['arms'][left]['metrics'],r['arms'][right]['metrics']) for r in rs]
            effects={m:np.array([100*(u[m]-v[m])/u[m] if u[m] else 0 for u,v in pairs]) for m in ('p95','mean_latency','makespan','all_forecast_mae')}
            tags_g={tag:[i for i,r in enumerate(rs) if tag==r['tag']] for tag in tags}
            metrics[name]=dict(mean_percent={m:float(a.mean()) for m,a in effects.items()},wins_p95=int(np.sum(effects['p95']>0)),
                        losses_p95=int(np.sum(effects['p95']<0)),p95_min_max_percent=[float(effects['p95'].min()),float(effects['p95'].max())],
                        per_segment_p95_percent={t:float(effects['p95'][ix].mean()) for t,ix in tags_g.items() if len(ix)==len(SEEDS)},
                        avg_forecast_coverage=float(np.mean([b['forecast_cases']/b['arrivals'] for a,b in pairs])),
                        mean_utilization=float(np.mean([b['realized_utilization'] for a,b in pairs])),
                        fraction_source_changes=float(np.mean([b['source_changes_at_start']/b['arrivals'] for a,b in pairs])))
        out['/'.join(map(str,k))]=dict(replicates=len(rs),complete=len(rs)==len(tags)*len(SEEDS),comparisons=metrics)
    result=dict(protocol=digest(PROTO),forecast_protocol=digest(FORECAST_PROTO),expected=18*len(tags)*len(SEEDS),
                finished=sum(len(x) for x in groups.values()),groups=out)
    atomic_json(OUT/'natural-closed-loop-results.json',result);print('normalized queue conditions',result['finished'],'/',result['expected'])
    if '8/70/0.5' in out:print('primary metrics',out['8/70/0.5']['comparisons'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','report']);p.add_argument('tag',nargs='?');p.add_argument('--deadline',default='2026-12-03T10:57:00+08:00');a=p.parse_args()
    if a.mode=='run':run(a.tag,datetime.fromisoformat(a.deadline).timestamp())
    else:summarize()
