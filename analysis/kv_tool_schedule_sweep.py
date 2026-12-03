"""Controlled locality-by-capacity sweep over frozen natural data, with a checkpoint for each order."""
import argparse
from collections import Counter
from datetime import datetime
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import json
import time
import numpy as np
import pyarrow.parquet as pq
from analysis.kv_cache_residency import Event,digest,rank,read
from analysis.kv_long_agent_policy import SEAL as MODEL,COHORT as TRAIN
from analysis.kv_long_agent_replication import get_chunks
from analysis.kv_long_input_settings import CUT
from analysis.kv_natural_tool_paths import Router
from analysis.kv_natural_tool_stream_inputs import SEAL,ROOT
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_overnight_screen import DIRS,OUT,atomic_json,fingerprint,private_rows

PROTO=OUT/'natural-schedule-sweep-protocol.md'
PUB=OUT/'natural-schedule-sweep'
SEEDS=(8123,19681,32303,54331,78283,90353)


def lanes(tag,packet):
    s,c=map(int,tag.split('-'));p=Path('..')/DIRS[s]/f'shard{s}.parquet'
    _,raw=next(get_chunks(pq.ParquetFile(p),[c]));streams=[];j=0
    for i,r in sorted(enumerate(raw),key=lambda t:rank(s,c*256+t[0])):
        tr=r['trajectory'];tr=json.loads(tr) if isinstance(tr,str) else tr
        n=sum(m['role']=='user' and bool((m['text'] or '').strip()) for m in tr[2:])
        assert all(e[0]==r['instance_id'] for e in packet['records'][j:j+n])
        streams.append(list(range(j,j+n)));j+=n
    assert j==len(packet['records'])
    for width in (1,8,32):
        ref=[]
        for k in range(0,len(streams),width):
            for lane in zip_longest(*streams[k:k+width]):ref.extend(i for i in lane if i is not None)
        assert ref==packet['orders'][str(width)]
    return streams


def mix(streams,width,continuation,seed,tag):
    rng=np.random.default_rng(int(fingerprint('natural-schedule-v1',tag,width,seed)[:16],16))
    order=[];same=0
    for begin in range(0,len(streams),width):
        active=[j for j,s in enumerate(streams[begin:begin+width]) if s];index=[0]*width;last=None
        while active:
            if last in active and (len(active)==1 or rng.random()<continuation):
                w=last
            else:
                others=[u for u in active if u!=last];w=others[int(rng.integers(len(others)))]
            same+=w==last
            stream=streams[begin+w];order.append(stream[index[w]]);index[w]+=1
            if index[w]==len(stream):active.remove(w)
            last=w
    assert sorted(order)==list(range(len(order)))
    return order,same


def run(tag,deadline,design=SEAL,protocol=PROTO,proof_file='natural-path-mask-concordance.json',stage=STAGE,output=PUB,conditions=None):
    cfg=read(design);assert tag in cfg['segments']
    f=ROOT/(tag+'.json.gz');info=read(OUT/('natural-tool-segment-'+tag+'.json'));assert digest(f)==info['private']
    d=private_rows(f);streams=lanes(tag,d);events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
    idx={u:{h:i for i,h in enumerate(ids)} for u,ids in d['units'].items()}
    labels=OUT/(stage+'-scores.npz');proof=read(OUT/proof_file)
    assert digest(labels)==proof['source'] and proof['errors']==0
    with np.load(labels) as zz:bank={u:zz[tag+'/'+u] for u in d['units']}
    @lru_cache(maxsize=1024)
    def accepted(u,h,z,n,visible):
        if h==z:return visible
        bits=bank[u][idx[u][z],idx[u][h]]
        return int(np.unpackbits(bits,bitorder='little',count=n)[n-visible:].sum())
    co=read(TRAIN);dev=set(co['development']);banned={r['repo'] for r in co['rows'] if r['id'] in dev}
    models=read(MODEL)['models']['development_median']['fit'];cut=read(CUT)['gap'][0]
    if conditions is None:conditions=[(w,p,b,s) for w in (8,32) for p in (0,50,90) for b in (16384,65536) for s in SEEDS]
    conditions.sort(key=lambda g:(0 if g[:3]==(8,50,65536) else 1,fingerprint('tool-sweep-run',*g)))
    for width,percent,budget,seed in conditions:
        if time.time()>=deadline:return
        path=output/f'{tag}-{width}-{percent}-{budget}-{seed}.json'
        if path.exists():continue
        order,consecutive=mix(streams,width,percent/100,seed,tag)
        arms={k:Router(k,0,models,banned,budget=budget,cutoff=cut) for k in ('context','history','gated')}
        last=None;repeat=0
        for j in order:
            e=events[j]
            repeat+=int(e.span is not None and e.span==last);last=e.span
            for a in arms.values():
                decision=a.choose(e,d['views'].__getitem__);origin,n=decision[4:6]
                actual=accepted(e.span,origin,e.prompt,e.size-32,n) if n else 0
                a.complete(e,decision,actual)
        stats={k:dict(counters=dict(a.count),work=np.sum(a.cover,axis=0).tolist(),path=fingerprint(a.worker),proof=fingerprint(a.proofs)) for k,a in arms.items()}
        comparisons={}
        for a in ('history','gated'):
            x,y=arms[a],arms['context'];delta=np.asarray(x.cover)[:,2]-np.asarray(y.cover)[:,2]
            comparisons[a]=dict(accepted_delta=int(delta.sum()),changed_workers=int(np.count_nonzero(np.array(x.worker)!=y.worker)),
                 higher=int(np.sum(delta>0)),lower=int(np.sum(delta<0)),per_arrival=float(delta.mean()))
        atomic_json(path,dict(protocol=digest(protocol),label_source=proof['source'],tag=tag,width=width,requested_percent=percent,
                  budget=budget,seed=seed,arrivals=len(order),consecutive_trajectory=consecutive,consecutive_focal_output=repeat,
                  arrival_order_sha=fingerprint(order),arms=stats,comparisons=comparisons))
        if (width,percent,budget)==(8,50,65536):print(datetime.now().isoformat(timespec='seconds'),path.name,comparisons,flush=True)


def report():
    from collections import defaultdict
    sets=defaultdict(list);tags=read(SEAL)['segments']
    for f in PUB.glob('*.json'):
        d=read(f);assert d['protocol']==digest(PROTO);sets[(d['width'],d['requested_percent'],d['budget'])].append(d)
    groups={}
    for key,records in sorted(sets.items()):
        complete=len(records)==len(tags)*len(SEEDS)
        assert len({(r['tag'],r['seed']) for r in records})==len(records)
        effects={}
        for a in ('history','gated'):
            by_seed=[];by_tag=[]
            for s in SEEDS:
                g=[r for r in records if s==r['seed']]
                if len(g)==len(tags):by_seed.append(sum(r['comparisons'][a]['accepted_delta'] for r in g)/sum(r['arrivals'] for r in g))
            for tag in tags:
                g=[r for r in records if tag==r['tag']]
                if len(g)==len(SEEDS):by_tag.append(sum(r['comparisons'][a]['accepted_delta'] for r in g)/sum(r['arrivals'] for r in g))
            n=sum(r['arrivals'] for r in records)
            effects[a]=dict(per_arrival=sum(r['comparisons'][a]['accepted_delta'] for r in records)/n,
              changes_per_1000=1000*sum(r['comparisons'][a]['changed_workers'] for r in records)/n,full_seed_rates=by_seed,
              full_segment_rates=by_tag,positive_records=sum(r['comparisons'][a]['accepted_delta']>0 for r in records),
              negative_records=sum(r['comparisons'][a]['accepted_delta']<0 for r in records))
        n=sum(r['arrivals'] for r in records)
        groups['/'.join(map(str,key))]=dict(complete=complete,records=len(records),schedules=SEEDS,distinct_segments=len(tags),
             per_seed_arrivals=n/len(SEEDS) if complete else None,observed_same_trajectory=sum(r['consecutive_trajectory'] for r in records)/n,
             same_tool_on_consecutive_arrivals=sum(r['consecutive_focal_output'] for r in records)/n,
             context_opportunities_per_1000=1000*sum(r['arms']['context']['counters'].get('guarded',0) for r in records)/n,effects=effects)
    out=dict(protocol=digest(PROTO),cells=groups,completed_records=sum(len(v) for v in sets.values()),expected=12*len(tags)*len(SEEDS))
    atomic_json(OUT/'natural-schedule-sweep-results.json',out);print('schedules',out['completed_records'],'/',out['expected'])
    if '8/50/65536' in groups:print('primary',groups['8/50/65536'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','report']);p.add_argument('tag',nargs='?');p.add_argument('--deadline',default='2026-12-03T10:57:00+08:00');a=p.parse_args()
    if a.action=='report':report()
    else:run(a.tag,datetime.fromisoformat(a.deadline).timestamp())
