"""Replicate an elevated historical-routing gain on unused source segments and fresh traffic orders."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_replication import PUB as SCAN
from analysis.kv_natural_tool_stream_inputs import prepare,SEAL as ORIGINAL
from analysis.kv_natural_tool_stream_device import submit,collect,controls
from analysis.kv_overnight_screen import DIRS,OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_tool_schedule_sweep import run as sweep
from analysis.kv_history_report import paired

PROTO=OUT/'natural-persistence-confirmation-protocol.md'
STAGE='natural-persistence-h100';DESIGN=OUT/'natural-persistence-design.json'
CONTROL='natural-persistence-controls.json';PROOF='natural-persistence-mask-concordance.json'
PUB=OUT/'natural-persistence-orders'
SEEDS=(281009, 389171, 476621, 578353, 657019, 743321, 846097, 991127)


def inputs():
    old=read(ORIGINAL)['segments'];used={int(t[:2]) for t in old}
    selected=[]
    for s in sorted(set(range(12))-used,key=lambda s:fingerprint('persistence-confirm-shard',s)):
        possibilities=[p.stem for p in SCAN.glob(f'{s:02}-*.json')]
        assert len(possibilities)==22
        tag=min(possibilities,key=lambda t:fingerprint('persistence-confirm-segment',t))
        c=int(tag[3:]);p=Path('..')/DIRS[s]/f'shard{s}.parquet'
        assert digest(p)==read(SCAN/(tag+'.json'))['source']
        selected.append((s,c,p))
    prepare(selected,DESIGN,STAGE,PROTO,CONTROL,True)


def run(tag):
    PUB.mkdir(exist_ok=True)
    conditions=[(32,k,65536,seed) for seed in SEEDS for k in (90,0)]
    sweep(tag,float('inf'),design=DESIGN,protocol=PROTO,proof_file=PROOF,stage=STAGE,output=PUB,conditions=conditions)


def report():
    spec=read(DESIGN);records=defaultdict(dict);sources={}
    for f in PUB.glob('*.json'):
        x=read(f);assert x['protocol']==digest(PROTO) and x['tag'] in spec['segments'];sources[f.name]=digest(f)
        records[x['requested_percent']][x['tag'],x['seed']]=x
    tags=spec['segments'];assert len(sources)==len(tags)*len(SEEDS)*2
    out={};weights={}
    for arm in ('history','gated'):
        rates={}
        for p,rr in records.items():
            n=sum(r['arrivals'] for r in rr.values())
            def rate(sub):
                return sum(x['comparisons'][arm]['accepted_delta'] for x in sub)/sum(x['arrivals'] for x in sub)
            by_tag={t:rate([rr[t,s] for s in SEEDS]) for t in tags}
            by_seed={str(s):rate([rr[t,s] for t in tags]) for s in SEEDS}
            weights={t:rr[t,SEEDS[0]]['arrivals'] for t in tags}
            rates[str(p)]=dict(per_arrival=rate(list(rr.values())),by_tag=by_tag,by_seed=by_seed,
                  segment_mean_interval=paired(list(by_tag.values())),positive_segments=sum(g>0 for g in by_tag.values()),distinct_arrivals=sum(weights.values()),
                  measured_same_session=sum(r['consecutive_trajectory'] for r in rr.values())/n,
                  adjacent_same_tool=sum(r['consecutive_focal_output'] for r in rr.values())/n,
                  context_opportunities_per_1000=1000*sum(r['arms']['context']['counters'].get('guarded',0) for r in rr.values())/n)
        contrast=[rates['90']['by_tag'][t]-rates['0']['by_tag'][t] for t in tags]
        out[arm]=dict(levels=rates,high_minus_low_paired=paired(contrast))
    hi=out['history']['levels']['90'];replicated=(hi['per_arrival']>0 and hi['segment_mean_interval']['family_bootstrap_95'][0]>0 and hi['positive_segments']>len(tags)/2)
    atomic_json(OUT/'natural-persistence-confirmation-results.json',dict(protocol=digest(PROTO),cases=sources,segments=tags,arrivals=weights,arms=out,positive_replicated=replicated))
    print('replicated',replicated,'history',out['history'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inputs','submit','collect','controls','run','report']);p.add_argument('tag',nargs='?');a=p.parse_args()
    if a.action=='inputs':inputs()
    elif a.action=='submit':submit(PRIVATE/STAGE)
    elif a.action=='collect':collect(PRIVATE/STAGE,STAGE,DESIGN)
    elif a.action=='controls':controls(STAGE,DESIGN,CONTROL,PROOF)
    elif a.action=='run':run(a.tag)
    else:report()
