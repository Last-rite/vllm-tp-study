"""Exact chronological decomposition of a path-dependent observed routing gain."""
import argparse
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,digest,read
from analysis.kv_long_agent_policy import SEAL as MODEL,COHORT as TRAIN
from analysis.kv_natural_tool_paths import Router
from analysis.kv_natural_tool_stream_inputs import SEAL,ROOT
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_natural_persistence_confirmation import DESIGN,STAGE as NEW_STAGE,PROOF as NEW_PROOF,SEEDS as NEW_SEEDS,PUB as NEW_ORDERS
from analysis.kv_tool_schedule_sweep import mix,lanes,SEEDS,PUB as OLD_ORDERS
from analysis.kv_online_context_policy import fraction_features
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-override-decomposition-protocol.md'
PUB=OUT/'natural-override-decomposition'


def run(tag,external):
    info=read(DESIGN if external else SEAL);assert tag in info['segments']
    source=OUT/((NEW_STAGE if external else STAGE)+'-scores.npz')
    proof=read(OUT/(NEW_PROOF if external else 'natural-path-mask-concordance.json'))
    assert digest(source)==proof['source'] and not proof['errors']
    f=ROOT/(tag+'.json.gz');assert digest(f)==read(OUT/('natural-tool-segment-'+tag+'.json'))['private']
    d=private_rows(f);streams=lanes(tag,d);index={u:{h:i for i,h in enumerate(ids)} for u,ids in d['units'].items()}
    with np.load(source) as f:masks={u:f[tag+'/'+u] for u in index}
    events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
    fitted=read(MODEL)['models']['development_median']['fit'];train=read(TRAIN);dev=set(train['development']);excluded={r['repo'] for r in train['rows'] if r['id'] in dev}
    @lru_cache(maxsize=4096)
    def accepted(u,h,z,n,visible):
        if h==z:return visible
        bits=masks[u][index[u][z],index[u][h]]
        return int(np.unpackbits(bits,bitorder='little',count=n)[n-visible:].sum())
    @lru_cache(maxsize=4096)
    def alternative(a,ah,b,bh,z,n):
        views={k:d['views'][v] for k,v in zip(('A','A2','B','B2','Z'),(a,ah,b,bh,z),strict=True)}
        item=dict(views=views,length=n);x=fraction_features(item,[0,0]);fb=signed_input(item)[1]
        return select(n*float(pred(fitted['context'],x['context'])),fb)
    def path(order,t,inspect=False):
        a=Router('history',0,fitted,excluded);discord=[]
        for i,j in enumerate(order):
            e=events[j];a.arm='history' if i<=t else 'context'
            before=len(a.proofs);q=a.choose(e,d['views'].__getitem__)
            if inspect and len(a.proofs)>before:
                o=[a.origins[w].cache[e.span] for w in range(2)]
                assert a.local[0].match(e)==a.local[1].match(e)
                reference=alternative(*o[0][:2],*o[1][:2],e.prompt,e.size-32)
                if reference!=q[1]:discord.append(i)
            n=q[5];a.complete(e,q,accepted(e.span,q[4],e.prompt,e.size-32,n) if n else 0)
        return np.asarray(a.cover),np.asarray(a.worker),discord
    orders=NEW_ORDERS if external else OLD_ORDERS;seeds=NEW_SEEDS if external else SEEDS
    PUB.mkdir(exist_ok=True)
    settings=[(32,90)] if external else [(8,50),(32,90)]
    for w,p in settings:
        for seed in seeds:
            name=f'{tag}-{w}-{p}-65536-{seed}.json';dest=PUB/name
            if dest.exists():continue
            ref=read(orders/name);order,_=mix(streams,w,p/100,seed,tag)
            base,bw,_=path(order,-1);hist,hw,sites=path(order,len(order),True)
            assert np.array_equal(base.sum(axis=0),ref['arms']['context']['work']) and np.array_equal(hist.sum(axis=0),ref['arms']['history']['work'])
            last=base;workers=bw;entries=[]
            for j,t in enumerate(sites):
                advanced,aw=(hist,hw) if j==len(sites)-1 else path(order,t)[:2]
                assert np.array_equal(last[:t],advanced[:t]) and np.array_equal(workers[:t],aw[:t]) and workers[t]!=aw[t]
                delta=advanced-last;work=delta.sum(axis=0);where=np.flatnonzero(delta[:,2]);flips=np.flatnonzero(aw!=workers)
                entries.append(dict(ordinal=t,decision_source=events[order[t]].span,immediate=int(delta[t,2]),future=int(work[2]-delta[t,2]),total=int(work[2]),
                         prefix_delta=int(work[0]),extra_verified_net=int(work[2]-work[0]),changed_arrivals=len(where),changed_workers=len(flips),
                         last_changed_work=int(where[-1]) if len(where) else None,last_changed_worker=int(flips[-1])))
                last=advanced;workers=aw
            assert np.array_equal(last,hist) and np.array_equal(workers,hw)
            total=int(hist[:,2].sum()-base[:,2].sum());assert sum(e['total'] for e in entries)==total==ref['comparisons']['history']['accepted_delta']
            atomic_json(dest,dict(protocol=digest(PROTO),schedule=digest(orders/name),tag=tag,independent=external,width=w,continuation=p,seed=seed,arrivals=len(order),overrides=entries,net=total))


def report():
    groups={}
    for f in sorted(PUB.glob('*.json')):
        r=read(f);assert r['protocol']==digest(PROTO)
        group=('independent' if r['independent'] else 'initial')+f"/{r['width']}/{r['continuation']}"
        groups.setdefault(group,[]).append(r)
    out={}
    for name,rs in groups.items():
        rows=[dict(e,tag=r['tag'],seed=r['seed']) for r in rs for e in r['overrides']];N=sum(r['arrivals'] for r in rs)
        order=sorted(rows,key=lambda e:-abs(e['total']))
        out[name]=dict(schedules=len(rs),original_segment_arrivals=N//len({r['seed'] for r in rs}),simulated_arrivals=N,override_count=len(rows),
                       totals={k:sum(e[k] for e in rows) for k in ('immediate','future','total','prefix_delta','extra_verified_net')},
                       sign_reversals=sum(e['immediate']*e['total']<0 for e in rows),largest_influences=order[:5],
                       positive=sum(e['total']>0 for e in rows),negative=sum(e['total']<0 for e in rows),
                       weighted_gain_without_largest=(sum(e['total'] for e in order[1:])/N if order else 0))
    atomic_json(OUT/'natural-override-decomposition-results.json',dict(protocol=digest(PROTO),groups=out))
    for k,r in out.items():print(k,r['schedules'],r['override_count'],r['totals'])


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['run','report']);a.add_argument('tag',nargs='?');a.add_argument('--external',action='store_true');args=a.parse_args()
    if args.action=='run':run(args.tag,args.external)
    else:report()
