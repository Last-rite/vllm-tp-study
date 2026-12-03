"""Place a request between one worker with reusable rows and one worker without them."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,digest,preferred,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_policy import COHORT as TRAIN,SEAL as MODEL
from analysis.kv_natural_count_calibration import FIT as COUNT_FIT
from analysis.kv_natural_tool_stream_inputs import ROOT,SEAL
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_natural_persistence_confirmation import DESIGN,STAGE as NEW_STAGE,PROOF
from analysis.kv_online_context_policy import context
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_transfer_eval import meta,pred
from analysis.kv_tool_queue_model import Model
from analysis.kv_tool_schedule_sweep import lanes

PROTO=OUT/'one-resident-dispatch-protocol.md';PUB=OUT/'one-resident-dispatch'
SEEDS=(6241,20947,71261)


class SingleResident(Model):
    def __init__(self,*args,mode,estimate,capture=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.mode=mode;self.estimate=estimate;self.receipts=[];self.examples=[];self.capture=capture
    def choose(self,e,t):
        w,forecast,source=super().choose(e,t)
        if e.span is None or e.length<2048 or e.task.rsplit('-',1)[0] in self.excluded:return w,forecast,source
        origins=[s.origin.cache.get(e.span) for s in self.server]
        if sum(o is not None for o in origins)!=1:return w,forecast,source
        resident=int(origins[1] is not None);origin=origins[resident];o=self.server[resident].observation.get(e.span)
        n=e.size-32;prefix=[s.prefix.match(e)*BLOCK for s in self.server]
        if (max(prefix)>e.length-e.size or origin[0]==e.prompt or origin[1] in (None,e.prompt) or not o or o[3]!=n):return w,forecast,source
        assert o[0]==origin[0] and o[1]==origin[1] and o[2]<=t
        base=[s.debt(t)+64+e.length-p for s,p in zip(self.server,prefix,strict=True)]
        cost=base[resident]-base[1-resident]
        rates=self.estimate(origin[0],origin[1],e.prompt,n,o[4])
        accepted=[n*(1-r) for r in rates]
        choices=[]
        for v in accepted:
            candidate=base.copy();candidate[resident]-=self.gamma*v
            choices.append(preferred([(-c,int(k==resident)) for k,c in enumerate(candidate)],self.decision_count%2))
        choose=w if self.mode=='default' else choices[int(self.mode=='history')]
        assert self.gamma or choose==w
        self.receipts.append((e.span,origin[0],e.prompt,n,resident,cost,accepted,choices,choose,w))
        if self.capture and max(prefix)==0:
            example=dict(unit=e.span,origin=origin[0],target=e.prompt,repo=e.task.rsplit('-',1)[0],length=n)
            if self.capture == 'forecasts':
                example.update(last=origin[1],prior_complete=o[2],time=t,N=e.length,
                               metadata=accepted[0]/e.length,history=accepted[1]/e.length,
                               carry=(n-o[4])/e.length,bound=n/e.length)
            self.examples.append(example)
        return choose,64+e.length-prefix[choose],origins[choose][0] if origins[choose] else None


def run(tag,external,capture=False):
    design=DESIGN if external else SEAL;assert tag in read(design)['segments']
    raw=OUT/((NEW_STAGE if external else STAGE)+'-scores.npz');proof=read(OUT/(PROOF if external else 'natural-path-mask-concordance.json'))
    assert proof['source']==digest(raw) and proof['errors']==0
    d=private_rows(ROOT/(tag+'.json.gz'));streams=lanes(tag,d);idx={u:{h:i for i,h in enumerate(ids)} for u,ids in d['units'].items()}
    with np.load(raw) as f:masks={u:f[tag+'/'+u] for u in idx}
    events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
    N=len(events);length=sum(e.length for e in events)
    @lru_cache(maxsize=8192)
    def actual(u,o,z,n,seen):
        if o==z:return seen
        return int(np.unpackbits(masks[u][idx[u][z],idx[u][o]],bitorder='little',count=n)[n-seen:].sum())
    absolute=read(COUNT_FIT)['models'];views=d['views']
    @lru_cache(maxsize=8192)
    def estimate(o,l,z,n,fail):
        v={k:views[h] for k,h in [('A',o),('B',o),('A2',l),('B2',l),('Z',z)]}
        e=dict(views=v,length=n);previous={k:tuple(t['tokens'][:t['start']]) for k,t in v.items()}
        oc=context(previous['Z'],previous['A']);pc=context(previous['Z'],previous['A2'])
        a,b,c=v['A'],v['A2'],v['Z'];rate=fail/n
        plain=np.r_[meta(e)[0],np.log(ratios(e)[0]),oc,pc,np.log1p([n,len(c['tokens']),c['start'],len(a['tokens']),a['start'],len(b['tokens']),b['start']])]
        return tuple(float(np.clip(pred(absolute[k],x),0,1)) for k,x in [('metadata',plain),('history',np.r_[plain,rate,rate*pc[0]])])
    fit=read(MODEL)['models']['development_median']['fit'];co=read(TRAIN);train=set(co['development'])
    banned={r['repo'] for r in co['rows'] if r['id'] in train}
    ctl0=read(OUT/'natural-tool-causal-paths.json')['individual']
    from analysis.kv_natural_tool_paths import replay
    total={}
    for width in (8,32):
        if external:
            bank={tag+'/'+u:arr for u,arr in masks.items()}
            # The same original synchronous ordinary-affinity path determines offered-load calibration.
            total[width]=replay(tag,d,bank,events,width,0,fit,banned)['arms']['affinity']['work']
        else:total[width]=ctl0[f'{tag}/{width}/0']['arms']['affinity']['work']
    trials=[(8,70,0)]+[(w,l,g) for w in (8,32) for l in (25,70,95) for g in (50,85)]
    trials.sort(key=lambda t:0 if t==(8,70,50) else 1);PUB.mkdir(exist_ok=True)
    for width,rho,pct in ([(8,70,50)] if capture else trials):
        gamma=pct/100;v=total[width];mean_D=64+(length-v[0]-gamma*(v[2]-v[0]))/N;wait=mean_D*(width/(2*rho/100)-1)
        for seed in (SEEDS[:1] if capture else SEEDS):
            dest=PUB/f'{tag}-{width}-{rho}-{pct}-{seed}.json'
            if dest.exists() and not capture:continue
            rng=np.random.default_rng(int(fingerprint('closed-tool-times-v1',tag,seed)[:16],16))
            think=rng.exponential(wait,N);initial=rng.exponential(wait,N);results={};stats={}
            for mode in (('metadata',) if capture else ('default','metadata','history')):
                m=SingleResident(events,views,fit,banned,actual,streams,think,initial,width,gamma,'context',
                                 forecast_cost=lambda o,l,z,n,fail:estimate(o,l,z,n,fail)[0],mode=mode,estimate=estimate,capture=capture)
                metrics=m.run();trace=fingerprint(m.routes.tolist(),m.arrivals.tolist(),m.end_times.tolist())
                results[mode]=dict(metrics=metrics,trace=trace,eligible=len(m.receipts),
                                   additional_overrides=sum(entry[-1]!=entry[-2] for entry in m.receipts))
                if capture:
                    assert trace==read(dest)['results']['metadata']['trace']
                    kind = 'forecasts' if capture == 'forecasts' else 'service'
                    atomic_json(PRIVATE/f'one-resident-{kind}-{tag}.json',dict(tag=tag,path=digest(dest),rows=m.examples))
                    return
                if mode=='metadata':
                    acc=Counter()
                    # Evaluator executes after the whole policy trace. No dispatch-time lookup of a target mask.
                    for u,o,z,n,w,gap,aa,choices,_,_ in m.receipts:
                        true=actual(u,o,z,n,n);adv=gamma*true-gap
                        acc['opportunities']+=1;acc['straddles']+=int(0<gap<gamma*n)
                        acc['metadata_abs_error']+=abs(aa[0]-true);acc['history_abs_error']+=abs(aa[1]-true)
                        acc['changed']+=int(choices[0]!=choices[1])
                        for k,ch in zip(('metadata','history'),choices,strict=True):
                            acc[k+'_regret']+=max(0,-adv if ch==w else adv)
                    stats=dict(acc)
            if gamma==0:assert len({v['trace'] for v in results.values()})==1
            atomic_json(dest,dict(protocol=digest(PROTO),panel='independent' if external else 'initial',tag=tag,seed=seed,
                       width=width,load=rho,gamma=gamma,results=results,offline_metadata_path=stats,N=N))


def report():
    sets=defaultdict(list);sources={}
    for f in PUB.glob('*.json'):
        v=read(f);assert v['protocol']==digest(PROTO)
        sets[(v['panel'],v['width'],v['load'],v['gamma'])].append(v);sources[f.name]=digest(f)
    out={}
    for (panel,w,r,g),rs in sorted(sets.items()):
        tags=read(DESIGN if panel=='independent' else SEAL)['segments'];N=sum(e['N'] for e in rs);ns=sum(e['offline_metadata_path'].get('opportunities',0) for e in rs)
        def total(k):return sum(e['offline_metadata_path'].get(k,0) for e in rs)
        def improve(e,a,b,key):
            v=e['results'];return 100*(v[a]['metrics'][key]-v[b]['metrics'][key])/v[a]['metrics'][key]
        effects={}
        for a,b in [('default','metadata'),('metadata','history')]:
            by={t:float(np.mean([improve(e,a,b,'p95') for e in rs if e['tag']==t])) for t in tags if sum(e['tag']==t for e in rs)==len(SEEDS)}
            effects[b+'_over_'+a]=dict(mean_p95_percent=float(np.mean([improve(e,a,b,'p95') for e in rs])),per_segment=by,
                                      segment_interval=paired(list(by.values())) if len(by)==len(tags) else None,
                                      wins=sum(improve(e,a,b,'p95')>0 for e in rs),losses=sum(improve(e,a,b,'p95')<0 for e in rs))
        out[f'{panel}/{w}/{r}/{g}']=dict(records=len(rs),complete=len(rs)==len(tags)*len(SEEDS),paired=effects,
              eligible_pct=100*ns/N,straddles_pct=100*total('straddles')/N,history_changes_pct=100*total('changed')/N,
              current_forecast_mae={a:total(a+'_abs_error')/max(1,ns) for a in ('metadata','history')},
              one_step_oracle_headroom_per_arrival=total('metadata_regret')/N,
              one_step_history_gain_per_arrival=(total('metadata_regret')-total('history_regret'))/N)
    atomic_json(OUT/'one-resident-dispatch-results.json',dict(protocol=digest(PROTO),sources=sources,cells=out))
    for k in ('initial/8/70/0.5','independent/8/70/0.5'):
        if k in out:print(k,out[k])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','report']);p.add_argument('tag',nargs='?');p.add_argument('--external',action='store_true');a=p.parse_args()
    if a.mode=='run':run(a.tag,a.external)
    else:report()
