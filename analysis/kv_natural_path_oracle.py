"""Whole-stream exact optimization over the two allowed choices at a genuine guarded arrival."""
import argparse
from collections import OrderedDict,defaultdict
from copy import copy
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,Origins,PrefixCache,digest,preferred,read
from analysis.kv_long_agent_policy import SEAL as MODEL,COHORT as TRAIN
from analysis.kv_natural_tool_paths import Router
from analysis.kv_natural_tool_stream_inputs import ROOT,SEAL
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_natural_persistence_confirmation import DESIGN,STAGE as EXT_STAGE,PROOF,SEEDS as EXT_SEEDS,PUB as EXT_ORDERS
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_tool_schedule_sweep import lanes,mix,SEEDS,PUB as OLD_ORDERS

PROTO=OUT/'natural-path-oracle-protocol.md';PUB=OUT/'natural-path-oracle'


class CacheState:
    def __init__(self):
        self.local=[PrefixCache(32768) for _ in 'AB'];self.origin=[Origins(32768) for _ in 'AB'];self.seen=[{},{}]
    def fork(self):
        new=CacheState()
        for j in range(2):
            new.local[j].blocks=self.local[j].blocks.copy()
            new.origin[j].cache=OrderedDict((k,v.copy()) for k,v in self.origin[j].cache.items())
            new.origin[j].used=self.origin[j].used;new.seen[j]=self.seen[j].copy()
        return new
    def key(self):
        return tuple((tuple(self.local[j].blocks),tuple((u,*v,self.seen[j].get(u) if v[1] is not None else None)
                       for u,v in self.origin[j].cache.items())) for j in range(2))
    def options(self,e,i,ordinary_max,excluded,rule="equal"):
        pre=[c.match(e) for c in self.local];o=[c.cache.get(e.span) for c in self.origin];n=e.size-32
        default=preferred([(v,int(r is not None)) for v,r in zip(pre,o)],i%2)
        start=e.length-e.size
        fits=(max(ordinary_max,*pre)*BLOCK<=start and (rule!='equal' or pre[0]==pre[1]))
        required=n
        if rule=='partial':
            fits=max(ordinary_max,*pre)*BLOCK<start+n
            required=(n+1)//2
        permitted=(e.span is not None and e.length>=2048 and e.task.rsplit('-',1)[0] not in excluded and fits
              and all(o) and len({o[0][0],o[1][0],e.prompt})==3 and all(r[1] is not None and r[1]!=e.prompt
              and self.seen[j].get(e.span,0)>=required for j,r in enumerate(o)))
        return default,permitted,pre,o
    def transition(self,e,j,p,o,lookup,apply=True):
        origin=o[0] if o is not None and not (p and p==e.usable) else None
        seen=max(0,e.size-32-max(0,p*BLOCK-e.length+e.size)) if origin is not None else 0
        accepted=lookup(e.span,origin,e.prompt,e.size-32,seen) if seen else 0
        if apply:
            if origin is not None:
                self.origin[j].verify(e);self.seen[j][e.span]=seen
            else:
                self.local[j].dense_completion(e);self.origin[j].admit(e)
                if len(self.seen[j])>2*max(1,len(self.origin[j].cache)):
                    self.seen[j]={k:v for k,v in self.seen[j].items() if k in self.origin[j].cache}
        return p*BLOCK+accepted


def run(tag,external):
    design=DESIGN if external else SEAL;assert tag in read(design)['segments']
    f=OUT/((EXT_STAGE if external else STAGE)+'-scores.npz')
    chk=read(OUT/(PROOF if external else 'natural-path-mask-concordance.json'));assert chk['source']==digest(f) and not chk['errors']
    payload=ROOT/(tag+'.json.gz');assert digest(payload)==read(OUT/('natural-tool-segment-'+tag+'.json'))['private']
    d=private_rows(payload);streams=lanes(tag,d);idx={u:{h:i for i,h in enumerate(ids)} for u,ids in d['units'].items()}
    with np.load(f) as f:bank={u:f[tag+'/'+u] for u in idx}
    events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
    m=read(MODEL)['models']['development_median']['fit'];tr=read(TRAIN);ids=set(tr['development']);excluded={r['repo'] for r in tr['rows'] if r['id'] in ids}
    @lru_cache(maxsize=8192)
    def get(u,o,z,n,seen):
        if o==z:return seen
        return int(np.unpackbits(bank[u][idx[u][z],idx[u][o]],bitorder='little',count=n)[n-seen:].sum())
    orders=EXT_ORDERS if external else OLD_ORDERS;PUB.mkdir(exist_ok=True)
    for width,p in ([(32,90)] if external else [(8,50),(32,90)]):
        for seed in (EXT_SEEDS if external else SEEDS):
            name=f'{tag}-{width}-{p}-65536-{seed}.json';dst=PUB/name
            if dst.exists():continue
            order,_=mix(streams,width,p/100,seed,tag);expected=read(orders/name)
            oracle=enumerate_order(events,order,excluded,get,d['views'],m)
            for variant in ('history','context'):
                assert oracle['controls'][variant]['total']==expected['arms'][variant]['work'][2]
            atomic_json(dst,dict(protocol=digest(PROTO),schedule=digest(orders/name),mask=chk['source'],
                       panel='independent' if external else 'initial',tag=tag,seed=seed,width=width,continuation=p,arrivals=len(order),**oracle))


def enumerate_order(events,order,excluded,get,views,models):
    fixed=[PrefixCache(65536) for _ in 'AB'];ordinary=[]
    for i,j in enumerate(order):
        e=events[j];a=[c.match(e) for c in fixed];ordinary.append(max(a));fixed[preferred(a,i%2)].dense_completion(e)
    controls={}
    for arm in ('context','history','myopic'):
        single=CacheState();router=Router(arm,0,models,excluded) if arm!='myopic' else None;total=0;active=0
        for i,j in enumerate(order):
            e=events[j];default,open_,pre,o=single.options(e,i,ordinary[i],excluded)
            active+=int(bool(open_))
            if router:
                before=router.count['guarded'];q=router.choose(e,views.__getitem__);chosen=q[1];n=q[5]
                assert bool(open_)==bool(router.count['guarded']-before) and (open_ or chosen==default)
                router.complete(e,q,get(e.span,q[4],e.prompt,e.size-32,n) if n else 0)
            elif open_:
                prices=[single.transition(e,k,pre[k],o[k],get,False) for k in (0,1)]
                chosen=preferred(prices,default)
            else:chosen=default
            v=single.transition(e,chosen,pre[chosen],o[chosen],get);total+=v
            if router:assert v==router.cover[-1][2]
        controls[arm]=dict(total=total,guarded=active)
    return dynamic_program(events,order,ordinary,excluded,get,controls)


def dynamic_program(events,order,ordinary,excluded,get,controls,rule='equal'):
    states=[(CacheState(),0,0,1)];visits=0;peak=1;merges=0
    for i,j in enumerate(order):
        e=events[j];expanded=[]
        for s,lo,hi,paths in states:
            default,unlocked,pre,orig=s.options(e,i,ordinary[i],excluded,rule)
            options=(0,1) if unlocked else (default,)
            for t,k in enumerate(options):
                dest=s.fork() if len(options)>1 and t==0 else s
                cost=dest.transition(e,k,pre[k],orig[k],get)
                expanded.append((dest,lo+cost,hi+cost,paths));visits+=1
        peak=max(peak,len(expanded))
        if len(expanded)>1 and (i%16==0 or len(expanded)>len(states)):
            buckets={}
            for s,lo,hi,paths in expanded:
                key=s.key()
                if key in buckets:
                    old,x,y,n=buckets[key];buckets[key]=(old,min(x,lo),max(y,hi),n+paths);merges+=1
                else:buckets[key]=(s,lo,hi,paths)
            states=list(buckets.values())
        else:states=expanded
        if len(states)>256 or visits>1_500_000:
            return dict(exact=False,completed_events=i+1,visits=visits,peak_states=peak,controls=controls)
    best=max(r[2] for r in states);worst=min(r[1] for r in states);assert all(worst<=p['total']<=best for p in controls.values())
    return dict(exact=True,completed_events=len(order),visits=visits,peak_states=peak,merged=merges,route_sequences=str(sum(r[3] for r in states)),
             optimum=best,minimum=worst,controls=controls)


def report():
    groups=defaultdict(list)
    for f in PUB.glob('*.json'):
        v=read(f);assert v['protocol']==digest(PROTO);groups[(v['panel'],v['width'],v['continuation'])].append(v)
    result={}
    for key,rs in groups.items():
        known=[r for r in rs if r['exact']];n=sum(r['arrivals'] for r in known)
        rates={}
        if known:
            base=sum(r['controls']['context']['total'] for r in known)
            rates={a:(sum(r[a] if a in ('optimum','minimum') else r['controls'][a]['total'] for r in known)-base)/n for a in ('optimum','myopic','history','minimum')}
        result['/'.join(map(str,key))]=dict(evaluated_orders=len(rs),exact=len(known),unresolved=[(r['tag'],r['seed']) for r in rs if not r['exact']],
                 exact_arrival_exposures=n,per_arrival_over_context=rates,largest_state_count=max(r['peak_states'] for r in rs))
    atomic_json(OUT/'natural-path-oracle-results.json',dict(protocol=digest(PROTO),groups=result))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','report']);p.add_argument('tag',nargs='?');p.add_argument('--external',action='store_true');a=p.parse_args()
    if a.action=='run':run(a.tag,a.external)
    else:report()
