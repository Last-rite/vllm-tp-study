"""Evaluate causally visible, widened guard conditions and their offline upper bounds."""
import argparse
from collections import defaultdict
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,PrefixCache,digest,preferred,read
from analysis.kv_long_agent_policy import COHORT
from analysis.kv_natural_count_calibration import FIT,features
from analysis.kv_natural_path_oracle import CacheState,dynamic_program
from analysis.kv_natural_tool_stream_inputs import ROOT,SEAL
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_natural_persistence_confirmation import DESIGN,STAGE as EXT_STAGE,PROOF,SEEDS as EXT_SEEDS,PUB as EXT_ORDERS
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_tool_schedule_sweep import lanes,mix,SEEDS,PUB as ORDERS
from analysis.kv_rag_transfer_eval import pred

PROTO=OUT/'natural-guard-expansion-protocol.md';PUB=OUT/'natural-guard-expansion'


def run(tag,external):
    src=DESIGN if external else SEAL;assert tag in read(src)['segments'];orders=EXT_ORDERS if external else ORDERS
    proof=read(OUT/(PROOF if external else 'natural-path-mask-concordance.json'))
    raw=OUT/((EXT_STAGE if external else STAGE)+'-scores.npz');assert digest(raw)==proof['source'] and not proof['errors']
    pack=ROOT/(tag+'.json.gz');assert digest(pack)==read(OUT/('natural-tool-segment-'+tag+'.json'))['private']
    d=private_rows(pack);lane=lanes(tag,d);idx={u:{h:i for i,h in enumerate(ids)} for u,ids in d['units'].items()}
    with np.load(raw) as f:bank={u:f[tag+'/'+u] for u in idx}
    events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
    co=read(COHORT);train=set(co['development']);banned={r['repo'] for r in co['rows'] if r['id'] in train}
    fit=read(FIT)['models'];PUB.mkdir(exist_ok=True)
    @lru_cache(maxsize=8192)
    def get(u,o,z,n,seen):
        if o==z:return seen
        bits=bank[u][idx[u][z],idx[u][o]]
        return int(np.unpackbits(bits,bitorder='little',count=n)[n-seen:].sum())
    @lru_cache(maxsize=8192)
    def rates(o,l,z,n,seen,failed):
        views=d['views'];vv={k:views[h] for k,h in [('A',o),('A2',l),('B',o),('B2',l),('Z',z)]}
        # The lexical and geometry transforms use no outcomes. Supply the observed sufficient counts separately.
        from analysis.kv_rag_transfer_eval import meta
        from analysis.kv_rag_attention_transport import ratios
        from analysis.kv_online_context_policy import context
        e=dict(views=vv,length=n);aa,hh,zz=vv['A'],vv['A2'],vv['Z']
        def start(v):return tuple(v['tokens'][:v['start']])
        oc=context(start(zz),start(aa));pc=context(start(zz),start(hh))
        x=np.r_[meta(e)[0],np.log(ratios(e)[0]),oc,pc,np.log1p([n,len(zz['tokens']),zz['start'],len(aa['tokens']),aa['start'],len(hh['tokens']),hh['start']])]
        frac=failed/seen;return [1-float(np.clip(pred(fit[k],v),0,1)) for k,v in [('metadata',x),('history',np.r_[x,frac,frac*pc[0]])]]
    seeds=EXT_SEEDS if external else SEEDS
    for seed in seeds:
        name=f'{tag}-32-90-65536-{seed}.json';dst=PUB/name
        if dst.exists():continue
        order,_=mix(lane,32,.9,seed,tag);reference=read(orders/name);proper=read(OUT/'natural-path-oracle'/name)
        exact=[PrefixCache(65536) for _ in 'AB'];ordinary=[]
        for i,j in enumerate(order):
            e=events[j];pre=[s.match(e) for s in exact];ordinary.append(max(pre));exact[preferred(pre,i%2)].dense_completion(e)
        arms={}
        for rule in ('equal','unequal','partial'):
            controls={}
            for mode in ('metadata','history','myopic'):
                st=CacheState();pub=[{},{}];total=0;eligible=0;partial=0;different_prefix=0
                for i,j in enumerate(order):
                    e=events[j];default,can,pre,orig=st.options(e,i,ordinary[i],banned,rule);w=default;n=e.size-32
                    if can:
                        visible=[n-max(0,x*BLOCK-e.length+e.size) for x in pre];assert min(visible)>0
                        eligible+=1;partial+=int(min(visible)<n or min(s[e.span] for s in st.seen)<n)
                        different_prefix+=int(pre[0]!=pre[1])
                        if mode=='myopic':v=[st.transition(e,k,pre[k],orig[k],get,False) for k in range(2)]
                        else:
                            r=[]
                            for j2,o in enumerate(orig):
                                source,last,seen,failed,previous_step=pub[j2][e.span]
                                assert previous_step<i and o[:2]==[source,last] and seen==st.seen[j2][e.span]
                                r.append(rates(source,last,e.prompt,n,seen,failed)[int(mode=='history')])
                            v=[pre[k]*BLOCK+visible[k]*r[k] for k in range(2)]
                        w=preferred(v,default)
                    origin=orig[w][0] if orig[w] is not None and not (pre[w] and pre[w]==e.usable) else None
                    reward=st.transition(e,w,pre[w],orig[w],get);total+=reward
                    if origin is not None:
                        seen=st.seen[w][e.span];accepted=reward-pre[w]*BLOCK
                        pub[w][e.span]=(origin,e.prompt,seen,seen-accepted,i)
                controls[mode]=dict(total=total,eligible=eligible,partial=partial,different_prefix=different_prefix)
            if rule=='equal':
                assert controls['myopic']['total']==proper['controls']['myopic']['total']
                assert controls['myopic']['eligible']==proper['controls']['myopic']['guarded']
            res=dynamic_program(events,order,ordinary,banned,get,controls,rule) if seed in seeds[:2] else {}
            if rule=='equal' and res:assert res['optimum']==proper['optimum'] and res['minimum']==proper['minimum']
            arms[rule]=dict(controls=controls,search={k:v for k,v in res.items() if k!='controls'})
        atomic_json(dst,dict(protocol=digest(PROTO),reference=digest(orders/name),tag=tag,seed=seed,panel='independent' if external else 'initial',
             baseline=reference['arms']['context']['work'][2],N=len(order),arms=arms))


def report():
    groups=defaultdict(list)
    for f in PUB.glob('*.json'):
        r=read(f);assert r['protocol']==digest(PROTO);groups[r['panel']].append(r)
    res={}
    for group,rs in groups.items():
        stats={}
        for rule in ('equal','unequal','partial'):
            n=sum(r['N'] for r in rs);delta=defaultdict(float);E=0
            for r in rs:
                a=r['arms'][rule]['controls'];E+=a['metadata']['eligible']
                delta['history_over_matched']+=a['history']['total']-a['metadata']['total']
                delta['metadata_over_original']+=a['metadata']['total']-r['baseline']
                delta['myopic_over_matched']+=a['myopic']['total']-a['metadata']['total']
            found=[r for r in rs if r['arms'][rule]['search'].get('exact')];attempts=sum(bool(r['arms'][rule]['search']) for r in rs)
            stats[rule]=dict(schedules=len(rs),eligible_per_1000=1000*E/n,per_arrival={k:v/n for k,v in delta.items()},
                     searches=attempts,exact=len(found),future_oracle_over_matched=(sum(r['arms'][rule]['search']['optimum']-r['arms'][rule]['controls']['metadata']['total'] for r in found)/sum(r['N'] for r in found)) if found else None)
        res[group]=stats
    atomic_json(OUT/'natural-guard-expansion-results.json',dict(protocol=digest(PROTO),panels=res))
    print(res)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','report']);p.add_argument('tag',nargs='?');p.add_argument('--external',action='store_true');a=p.parse_args()
    if a.action=='run':run(a.tag,a.external)
    else:report()
